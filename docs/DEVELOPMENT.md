# Development Guide

## Local Setup

Python 3.11 through 3.14 and [uv](https://docs.astral.sh/uv/) are supported by
the initial project configuration.

```powershell
uv sync --group dev
uv run pytest
uv run mathfactory --help
```

`uv.lock` records the resolved dependency versions. Regenerate it deliberately
when dependencies change, review the diff, and run the complete test suite.

## Common Commands

```powershell
# Show registered generators and verifiers.
uv run mathfactory list-plugins

# Run deterministic generator/verifier fuzz tests.
uv run mathfactory selftest --samples 1000

# Generate with the persistent SQLite dedup backend.
uv run mathfactory generate --count 25 --workers 1 --dedup-backend sqlite --dedup-path outputs/dedup.sqlite

# Tune recovery granularity and shard size. The effective shard size is
# min(--task-batch-size, --shard-size); smaller task batches commit more often.
uv run mathfactory generate --count 100000 --dedup-backend sqlite --task-batch-size 1000 --shard-size 100000

# Resume an interrupted SQLite run with the same run ID and generation config.
uv run mathfactory generate --count 25 --workers 1 --dedup-backend sqlite --dedup-path outputs/dedup.sqlite --run-id my-run

# Reproduce the 1M-candidate backend equivalence/performance benchmark.
uv run python benchmarks/dedup_1m.py

# Verify train/test structure isolation across all exported shards.
uv run mathfactory check-splits --dataset-root outputs/tier1

# Verify one candidate against a dataset row stored as JSON.
uv run mathfactory verify --row row.json --candidate "42"

# Display committed generation manifests.
uv run mathfactory dashboard --manifest-dir audits/generation
```

## Quality Gates

Before accepting a generator:

1. Generate at least 1,000 seeded problems successfully.
2. Verify every generated answer independently.
3. Confirm malformed and deliberately incorrect candidates are rejected.
4. Confirm supplied derivation steps are checked when claiming L3.
5. Inspect a sample for wording, degeneracy, and mathematical value.
6. Add regression tests for every discovered failure.

Never weaken verification or deduplication to improve throughput.

## Generated Files

Generated Parquet shards, local databases, model files, and caches are ignored by
Git. Small audit manifests under `audits/generation/` may be committed. A
manifest is evidence about a run, not proof that its verifier is bug-free.

Split assignment uses dataset-wide policy `v1` (fixed seed and 5% test fraction)
independent of the generation seed. Do not change that policy within a dataset
version. Use `mathfactory check-splits --dataset-root <path>` before publication
to validate the union of all exported shards.

## GitHub Actions

CI is intentionally deferred while the repository is local. When the project is
published, add a workflow that installs from `uv.lock`, runs Ruff and pytest,
and exercises a small deterministic generation/export/verification round trip.
