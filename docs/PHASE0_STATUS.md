# Phase 0 Status

**Date:** 2026-12-27
**Status:** Functional foundation complete; not yet a production-scale dataset
release.

## Implemented

- `src/mathfactory/` package and `mathfactory` CLI.
- Deterministic seed derivation and UUIDv5 record identifiers.
- Separate generator and verifier registries.
- Structured JSON logging option.
- Ordered, fixed-batch process-pool generation using caller-supplied
  worker-independent seeds. Worker count does not affect row order or first-wins
  deduplication outcomes.
- Independent L2 answer and L3 step verifiers for three pilot generators:
  - `msc05_combinations_v1`
  - `msc15_linear_system_v1`
  - `msc26_polynomial_derivative_v1`
- Candidate parsers for exact integers, rationals, JSON matrices, and an
  AST-whitelisted SymPy expression grammar with integer, exponent, value-bit,
  syntax-tree, and expansion-complexity limits. Python/SymPy eval-based parsing
  is not used.
- Exact normalized-text hashes, same-structure SimHash near-duplicate detection,
  canonical SymPy fingerprints with exponent preservation, framing caps, a fixed
  dataset-wide split policy, and exported-shard split-isolation validation.
- Verification yield, unique-structure rate, branch/difficulty/verification
  histograms, rejection counts, and attempt-based two-window saturation tracking.
- Deterministic batch-boundary saturation stopping so a saturated generator does
  not continue consuming workers or writing rows.
- ZSTD-compressed Parquet export using the architecture schema.
- Rejection of unverified or insufficiently verified rows at the storage gate.
- Binding of each passing verification result to the generator-declared verifier
  ID, problem text, supplied solution steps, and exact candidate-answer string.
  Replaying a receipt against a different problem, steps, or answer is rejected
  by the storage gate.
- Rejection of rows with non-empty solution steps unless verification reaches
  L3 or L4.
- Small JSON audit manifests with Git state, dependency versions, configuration,
  seeds, preflight self-test reports, run statistics, output sizes, and SHA-256
  output hashes.
- `mathfactory_rlvr.verify_answer()` and detailed verification API.
- Unit tests, safe-parser tests, mutation tests, pipeline tests, and a 1,000-case
  self-test command for every pilot generator. `mathfactory generate` runs the
  preflight self-test by default; `--skip-selftest` is an explicit development
  escape hatch.
- Draft dataset card and an open license decision register.

## Verification Performed

- Ruff: all source and test checks pass.
- pytest: 51 tests pass.
- `mathfactory selftest --samples 1000`: all three pilot generators pass all
  generated-answer, incorrect-candidate, and invalid-step checks.
- Single-worker and two-worker runs produce identical ordered IDs and splits.
- Split assignment is stable across different master seeds, and combined shard
  validation finds no train/test structural overlap.
- Resource-exhaustion and unsafe-syntax parser cases are rejected.
- Two independent 300-attempt runs with the same seed produced byte-identical
  Parquet shards.
- Generated rows round-trip through Parquet and pass the RLVR API.

## Known Limitations Before Wave 1 Scale

1. **Deduplication is in-memory.** It is suitable for the Phase 0 pilot, not yet
   for 10M–30M rows. Add a benchmarked SQLite/LMDB/RocksDB-backed gate before
   scaling, including persistence and crash recovery.
2. **Coverage is only three narrow generators.** MSC2020 breadth remains Wave 1
   work.
3. **Difficulty values are generator-assigned, not calibrated** against a baseline
   model or human review.
4. **Only L2/L3 symbolic verification is implemented.** L1 numeric and L4 formal
   proof paths remain future work. The `z3-solver` dependency is reserved for a
   future Z3 verifier; no current generator claims a Z3 check.
5. **Public-benchmark contamination checks are not implemented yet.**
6. **Human quality inspection has not occurred.** Deterministic validity does
   not establish pedagogical quality or framing diversity.
7. **Structural canonicalization is pilot-specific in practice.** Each new
   generator needs structural-key review to avoid both false merges and missed
   duplicates.
8. **No license has been selected and no dataset has been published.**

## Pre-Wave-1 Design

Before adding multi-framing generators, adopt the spec-first contract in
[FRAMING_AND_VERIFICATION.md](FRAMING_AND_VERIFICATION.md). Before scaling
volume, implement and benchmark the persistent sink described in
[PERSISTENT_DEDUP.md](PERSISTENT_DEDUP.md).

## Next Engineering Step

Benchmark the pipeline at 100k–1M generated candidates, measure acceptance and
memory behavior, then replace the in-memory deduplication state with a persistent
indexed store before attempting Wave 1 volume.
