# Persistent Deduplication Recommendation

**Status:** Recommended before Wave 1 volume generation

## Current Limitation

`DedupGate` is an in-memory, single-process sink. It is deterministic and easy to
test, but its memory use grows with every exact hash, structure, framing, and
near-duplicate fingerprint. It is not suitable for 10M–30M rows or crash-safe
resume.

## Recommendation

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
- Record the database path, schema version, and pre/post-run database hashes in
  the audit manifest. A run's accepted rows depend on prior dedup state, so the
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

### Crash Recovery

- Commit batch transactions atomically with a small `run_progress` record.
- On restart, resume at the first uncommitted deterministic batch.
- Re-running an already committed batch must be detected by batch ID rather
  than silently double-counting it.
- Keep Parquet shard writes and the dedup transaction coordinated: write to a
  temporary shard, commit dedup, then atomically rename the shard.

### Benchmark Gate

Before Wave 1 volume:

1. Replay at least 1M candidates through both in-memory and SQLite sinks.
2. Compare decisions, splits, and row order exactly.
3. Measure rows/second, database size, commit latency, and recovery behavior.
4. Only then tune page size/cache or consider LMDB/RocksDB.

The interface, not the backend, should be the long-lived contract.
