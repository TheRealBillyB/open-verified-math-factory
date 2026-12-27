# Persistent Deduplication Recommendation

**Status:** Implemented in `src/mathfactory/dedup_sqlite.py`; benchmarked at 1M candidates

## Implementation Notes

Use `--dedup-backend sqlite` (optionally `--dedup-path`) to select the
persistent sink. The default remains `memory` for lightweight tests and pilots.

The implementation includes:

- Single-writer SQLite transactions aligned with fixed generation batches.
- Two-phase Parquet publication: temporary shard, SQLite commit, atomic rename.
- Recovery of committed-but-unpublished shards using the `batches` table.
- Fingerprints stored as 8-byte BLOBs covering the full unsigned 64-bit range.
- Schema versioning, per-batch metadata, and database hashes in run manifests.

## Current Limitation

The in-memory gate remains available and is still the default. It is suitable for
tests and small pilots, but its memory use grows with every exact hash,
structure, framing, and near-duplicate fingerprint. Use the SQLite backend for
Wave 1 volume.

## Compact Resume State

Per-batch `stats_json` cells contain only counters and a unique-structure count;
they do not contain per-attempt history. `RunStats` no longer clones or stores
the full structure set.

Novelty is tracked in SQLite:

- `verified_structures(run_id, structure_hash)` for per-run unique-structure
  metrics.
- `generator_structures(run_id, generator_id, structure_hash)` for per-run
  saturation novelty.
- `saturation_state(run_id, generator_id, state_json)` for the bounded window
  deque and saturation flags.

These tables grow with distinct structures (not with repeated attempts), and
each batch writes O(batch_size) rows while the per-batch stats snapshot remains
constant-sized.

## Shard Sizing

`--task-batch-size` controls dedup transaction granularity. The effective shard
size is `min(--task-batch-size, --shard-size)`. The default task batch is 10,000
candidates; set it lower for more frequent recovery points or higher to produce
fewer, larger Parquet shards.

Implement a **SQLite-backed sink** behind the existing `DedupGate` interface and
keep the current in-memory implementation for tests and small pilots.

SQLite is the best first step because it is embedded, transactional, available
in Python's standard library, and sufficient for a single-writer pipeline. Move
to LMDB/RocksDB only if measurements show SQLite is the bottleneck.

### Ownership and Determinism

- Only the main sink writes to the database. Worker processes generate and
  verify; they never touch dedup state.
- Process batches in the same deterministic order as export.
- Commit once per fixed generation batch, in batch order. First-wins outcomes
  must remain independent of worker count.
- Record the database path, schema version, and post-run database hash in the
  audit manifest. A run's accepted rows depend on prior dedup state, so the
  snapshot identity is part of reproducibility.

### Suggested Schema

```sql
CREATE TABLE exact_hashes (
    exact_hash BLOB PRIMARY KEY
) WITHOUT ROWID;

CREATE TABLE structures (
    structure_hash BLOB PRIMARY KEY,
    split TEXT NOT NULL,
    row_count INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE structure_framings (
    structure_hash BLOB NOT NULL,
    framing_type TEXT NOT NULL,
    PRIMARY KEY (structure_hash, framing_type)
) WITHOUT ROWID;

CREATE TABLE structure_fingerprints (
    structure_hash BLOB NOT NULL,
    fingerprint INTEGER NOT NULL,
    PRIMARY KEY (structure_hash, fingerprint)
) WITHOUT ROWID;
```

Store 32-byte SHA-256 digests as BLOBs rather than hex strings. Keep framing
rows and fingerprints in child tables so updates are atomic.

### Query and Transaction Pattern

For each candidate, in one transaction:

1. Check/insert the exact hash.
2. Load the structure row (or create it with the fixed split policy).
3. Check framing cap and framing-type uniqueness.
4. Check near fingerprints only within that structure.
5. Insert framing/fingerprint rows and update the structure count.

Use `INSERT ... ON CONFLICT` / conditional updates where useful. With the
single-writer sink, contention is low; correctness comes from transaction
boundaries and deterministic ordering.

Recommended pragmas to benchmark:

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;
```

### Run Scope

Use one database per dataset version when duplicate control must span multiple
generation runs. For independent experiments, use a separate database or a
run-local database so prior experiments do not suppress new rows.

A generation run should fail if it is pointed at a database whose split policy
or dedup schema version does not match the manifest.

### Near-Duplicate Scope

The current same-structure fingerprint check needs only a short list per
structure (bounded by the framing cap). Do not add a global SimHash/MinHash
index until there is a measured need for cross-structure near-duplicate
suppression.

If cross-structure suppression is added later, use deterministic band tables:

```sql
CREATE TABLE fingerprint_bands (
    band_id INTEGER NOT NULL,
    band_value INTEGER NOT NULL,
    structure_hash BLOB NOT NULL,
    PRIMARY KEY (band_id, band_value, structure_hash)
) WITHOUT ROWID;
```

Candidates must still be compared by the same exact Hamming/Jaccard rule as the
in-memory implementation so backend choice does not change acceptance.

### Resume Semantics

A crashed SQLite run is resumed by rerunning the same command with the same
`--run-id` and generation-affecting configuration. Worker count and preflight
self-test settings may change.

On resume, the pipeline:

1. Recovers committed-but-unpublished shards for the run.
2. Restores per-batch statistics and saturation state.
3. Skips already committed batch indices.
4. Continues at the next shard index and writes one final manifest containing
   recovered and newly written shards.

A different `--run-id` starts a separate run; it does not absorb the old run's
shards or manifest. Completed runs are immutable and must use a new ID.

- Commit batch transactions atomically with a `batches` record.
- On restart, recover only batches not yet marked `published`; verify hashes and
  row counts, publish the shard, and mark the batch published.
- Re-running an already committed batch must be detected by batch ID rather
  than silently double-counting it.
- Keep Parquet shard writes and the dedup transaction coordinated: write to a
  temporary shard, commit dedup, then atomically rename the shard.
- Remove uncommitted temporary shards only after recovery has completed.

### Benchmark Gate

Before Wave 1 volume:

1. Replay at least 1M candidates through both in-memory and SQLite sinks.
2. Compare decisions, splits, and row order exactly.
3. Measure rows/second, database size, commit latency, and recovery behavior.
4. Only then tune page size/cache or consider LMDB/RocksDB.

### 1M-Candidate Result

`benchmarks/dedup_1m.py` replayed 1,000,000 candidates (1,000 per batch) through
both backends with identical decisions, splits, rejection counts, and Parquet
row ordering. It also ran a crash-recovery probe.

| Metric | Result |
|---|---:|
| Accepted | 749,498 |
| Rejected | 250,502 |
| Exact duplicates rejected | 752 |
| Framing-cap rejections | 248,846 |
| Framing-type rejections | 904 |
| In-memory dedup time | 26.53 s |
| SQLite dedup time | 126.67 s |
| Parquet writing time (both backends) | 46.34 s |
| Parquet rows per backend | 749,498 |
| Parquet bytes per backend | 57.65 MB |
| SQLite database size | 117.18 MB |
| Decision stream SHA-256 | `2e6596863d8806da17b3092a4666a5dc973d2d586f23a1843e7da34ae58a72e3` |
| Row-order SHA-256 | `244123835c1b7181130545ed9c1742ef987bbb611eead13ab1add7099cb59870` |
| Recovery probe | 100 rows recovered in 0.0040 s |

SQLite is slower per candidate (roughly 7.9k candidates/s versus 37.7k in this
run) because of indexed reads/writes, but it provides bounded memory and
crash-safe resume. The result is recorded in
`benchmarks/results/dedup_1m.json`.

A separate 100,000-candidate `run_generation()` probe exercised the SQLite
pipeline path directly with saturation disabled for the probe. It completed in
3.31 s with a maximum per-batch `stats_json` size of **279 bytes**, demonstrating
that resume snapshots do not grow with total candidates.

The interface, not the backend, should be the long-lived contract.
