# Phase 0 Status

**Date:** 2026-12-31
**Status:** Phase 0 and Wave 1 complete; Wave 2 Batches 1–3 and L3 Upgrade
Batches 1–3 reviewed; Wave 2 Batch 4, Depth Batches 1–6, and multimodal/preset
packaging implemented and pending external review.

## Implemented

- `src/mathfactory/` package and `mathfactory` CLI.
- Deterministic seed derivation and UUIDv5 record identifiers.
- Separate generator and verifier registries.
- Structured JSON logging option.
- Ordered, fixed-batch process-pool generation using caller-supplied
  worker-independent seeds. Worker count does not affect row order or first-wins
  deduplication outcomes.
- Independent L2 answer and L3 step verifiers for three pilot families:
  - `msc05_combinations_v1`
  - `msc15_linear_system_v1`
  - `msc26_polynomial_derivative_v1`
- Spec-first verification for the linear-system pilot, including a second
  registered framing `msc15_linear_system_word_v1`. Both framings share the same
  canonical `problem_spec`, `spec_hash`, structure, answer, and steps for a given
  seed while rendering different prose. Shared `structure_family` and
  `seed_scope` keep split assignment and framing caps aligned across framings.
- Candidate parsers for exact integers, rationals, JSON matrices, and an
  AST-whitelisted SymPy expression grammar with integer, exponent, value-bit,
  syntax-tree, and expansion-complexity limits. Python/SymPy eval-based parsing
  is not used.
- Exact normalized-text hashes, same-structure SimHash near-duplicate detection,
  canonical SymPy fingerprints with exponent preservation and
  non-commutative-safe argument ordering, framing caps, a fixed dataset-wide
  split policy, and exported-shard split-isolation validation.
- Verification yield, unique-structure rate, branch/difficulty/verification
  histograms, rejection counts, and attempt-based two-window saturation tracking.
- Deterministic batch-boundary saturation stopping so a saturated generator does
  not continue consuming workers or writing rows.
- ZSTD-compressed Parquet export using the architecture schema, including
  canonical JSON `problem_spec` and `spec_hash` columns for spec-first rows.
- Rejection of unverified or insufficiently verified rows at the storage gate.
- Binding of each passing verification result to the generator-declared verifier
  ID, problem spec, problem text, supplied solution steps, and exact
  candidate-answer string. Replaying a receipt against a different spec,
  problem, steps, or answer is rejected by the storage gate.
- Rejection of rows with non-empty solution steps unless verification reaches
  L3 or L4.
- Small JSON audit manifests with Git state, dependency versions, configuration,
  seeds, preflight self-test reports, run statistics, output sizes, dedup backend
  identity, and SHA-256 output hashes.
- `mathfactory_rlvr.verify_answer()` and detailed verification API with optional
  `steps` for L3 grading and strict `problem_spec`/`spec_hash` validation.
- A SQLite persistent dedup backend with two-phase Parquet publication,
  committed-shard recovery, and same-run-ID resume that restores statistics and
  saturation state. RLVR rejects rows whose `problem_spec` does not match the
  stored `spec_hash`.
- Compact per-batch statistics and saturation snapshots. SQLite novelty state is
  stored in indexed tables rather than replayed from per-attempt history, so
  resume does not serialize an unbounded attempt log.
- `--task-batch-size` controls dedup transaction granularity; effective shard
  size is `min(--task-batch-size, --shard-size)`.
- Unit tests, safe-parser tests, mutation tests, pipeline tests, backend
  equivalence tests, and 1,000-case self-tests for every registered generator.
  `mathfactory generate` runs the preflight self-test by default;
  `--skip-selftest` is an explicit development escape hatch.
- Draft dataset card and adopted licensing notices (Apache-2.0 code and
  CC-BY-4.0 data/documentation, Copyright 2026 TheRealBillyB).

## Verification Performed

- Ruff: all source and test checks pass.
- pytest: 4761 tests pass, including the global 350/350 L3 and L2-fallback
  regression plus diagram, preset, release-audit, and licensing coverage.
- `run_selftest(..., samples=1000, master_seed=42)`: all 47 final-batch L3
  variants and both Legendre-expansion variants pass generated-answer,
  mutant-answer, corrupted-step, and extra-step checks (49,000 samples), as do
  the six pilot variants (6,000 samples). Together with earlier batch
  validation, all 350 registered variants now have 1,000-sample validation.
  L3 coverage is 350 of 350 variants (100%).
- Single-worker and two-worker runs produce identical ordered IDs and splits.
- Split assignment is stable across different master seeds, and combined shard
  validation finds no train/test structural overlap.
- Resource-exhaustion and unsafe-syntax parser cases are rejected.
- Two independent 300-attempt runs with the same seed produced byte-identical
  Parquet shards.
- Generated rows round-trip through Parquet and pass the RLVR API.
- The 1M-candidate dedup benchmark produced identical decision streams and
  Parquet row ordering for the in-memory and SQLite backends. It also verified
  committed-shard recovery after a simulated mid-publication crash; see
  `benchmarks/results/dedup_1m.json`.
- A `run_generation()` scaling regression verifies compact per-batch SQLite
  snapshots and per-run novelty accounting. A 100,000-candidate direct pipeline
  probe recorded a maximum `stats_json` size of 279 bytes.

## Known Limitations Before Wave 1 Scale

1. **SQLite is benchmarked at 1M, not yet at 10M–30M.** The persistent backend is
   implemented and equivalent at 1M candidates, but larger runs still need
   memory, commit-latency, and recovery validation on the target workstation.
2. **Coverage is still shallow relative to full MSC2020.** Wave 1, Wave 2
    Batches 1–4, and Depth Batches 1–6 now provide 171 structure families (350
    variants), covering all 60 mathematical top-level branches and 150
    three-character sub-branches; broader sub-branch depth remains future work.
3. **Difficulty values are generator-assigned, not calibrated** against a baseline
   model or human review.
4. **Only L2/L3 symbolic verification is implemented.** L1 numeric and L4 formal
   proof paths remain future work. Z3 is used for SAT and circuit-equivalence
   verifiers.
5. **Public-benchmark contamination checks are not implemented yet.**
6. **Human quality inspection has not occurred.** Deterministic validity does
   not establish pedagogical quality or framing diversity.
7. **Structural canonicalization is pilot-specific in practice.** Each new
   generator needs structural-key review to avoid both false merges and missed
   duplicates.
8. **No dataset has been published.** Code is licensed Apache-2.0 and
   datasets/documentation are CC-BY-4.0, Copyright 2026 TheRealBillyB; no
   dataset release has been published yet.

## L3 Upgrade Batch 1

L3 Upgrade Batch 1 is implemented and independently reviewed. It upgrades
21 older L2-only families (43 variants) to canonical independently verified
JSON solution steps while preserving all prompts, specs, answers, structure
keys, and split assignments. L3 coverage rises from 218 to 261 of 350
registered variants. The same batch fixes Cesàro-limit semantics, scales
measure-preserving orbit lengths, and corrects finite-difference grammar. See
[L3_UPGRADE_BATCH1.md](L3_UPGRADE_BATCH1.md).

## L3 Upgrade Batch 2

L3 Upgrade Batch 2 is implemented and independently reviewed. It upgrades
21 more older L2-only families (42 variants) to canonical independently
verified JSON solution steps while preserving all prompts, specs, answers,
structure keys, and split assignments. Coverage rises from 261 to 303 of 350
registered variants. See [L3_UPGRADE_BATCH2.md](L3_UPGRADE_BATCH2.md).

## L3 Upgrade Batch 3

L3 Upgrade Batch 3 is implemented and independently reviewed. It upgrades
the final 21 older L2-only families (47 variants), converts six original pilot
families to canonical JSON steps, and adds a global L3/L2 regression over all
350 variants. The factory now has 100% L3 coverage. The batch also replaces
generic Legendre integration with direct exact polynomial integration while
preserving byte-identical outputs. See
[L3_UPGRADE_BATCH3.md](L3_UPGRADE_BATCH3.md).

## Multimodal Diagrams and Preset Packaging

The deterministic diagram renderer and Hugging Face preset/audit milestone is
implemented and pending independent review. It adds 25 diagram task types
(48 variants) with pure-Python SVG and Pillow PNG rendering, schema 2.1.0
native Image columns, resumable `1m_text`/`1m_multimodal`/`10m`/`50m` presets,
and `mathfactory audit-release`. Dry runs produced 3,500 text rows across all
350 variants and 1,000 multimodal rows across all 48 diagram variants with zero
split leakage and 100% sampled L3/diagram validity. See
[MULTIMODAL_AND_PACKAGING.md](MULTIMODAL_AND_PACKAGING.md).

## Depth Batch 6

Depth Batch 6 is implemented and pending independent review. It adds 15
L3-first families (30 variants) across 11Y, 13B, 16D, 20E, 26E, 28D, 34K,
40C, 42B, 47B, 51A, 54E, 65N, 70H, and 81Q, reaching 150 three-character
sub-branches. It also bounds quadratic interval-map orbit size, replaces full
category composition tables with bounded query lists, and polishes reflection
and monomial-ideal wording. The collection now has 171 structure families, 350
registered variants, and 150 three-character sub-branches. See
[DEPTH_BATCH6.md](DEPTH_BATCH6.md).

## Depth Batch 5

Depth Batch 5 is implemented and pending independent review. It adds 15
L3-first families (30 variants) across 03D, 06D, 11F, 11J, 14M, 18A, 20G,
26D, 34D, 35F, 37E, 51F, 60K, 65M, and 68W. It also fixes literal
placeholder, matrix-rendering, complex-encoding, and coefficient-notation
issues in Batch 4 prompts, with a global placeholder regression. The
collection now has 156 structure families, 320 registered variants, and 135
three-character sub-branches. See [DEPTH_BATCH5.md](DEPTH_BATCH5.md).

## Depth Batch 4

Depth Batch 4 is implemented and pending independent review. It adds 15
L3-first families (30 variants) across 03E, 05E, 11E, 11R, 13F, 16S, 20F,
30B, 33B, 46B, 60F, 62C, 68R, 91B, and 93C. It also removes construction-mode
spoilers from finite-lattice, planar-ODE, and conic–conic prompts, introduces
coupled non-diagonal node Jacobians, and replaces raw JSON prose in the
lattice-polytope and Riemannian-metric families. The collection now has 141
structure families, 290 registered variants, and 120 three-character
sub-branches. See [DEPTH_BATCH4.md](DEPTH_BATCH4.md).

## Depth Batch 3

Depth Batch 3 is implemented and pending independent review. It adds 15
L3-first families (30 variants) across 03C, 06B, 11C, 11G, 12F, 14Q, 20C,
30C, 34C, 35J, 42C, 52B, 53C, 62H, and 65L, plus quick-polish fixes to biased
gambler's-ruin sizing, bivariate resultant diversity, order-statistic wording
and scaling, interior Green evaluations, and signed line rendering. The
collection now has 126 structure families, 260 registered variants, and 105
three-character sub-branches. See [DEPTH_BATCH3.md](DEPTH_BATCH3.md).

## Depth Batch 2

Depth Batch 2 is implemented and pending independent review. It adds the
requested 16 L3-first families plus a 17th `05D` family to reach 90
three-character sub-branches despite the pre-existing `05C50` bridge. The 17
families (34 variants) cover 05B/05C/05D, 11B/11N, 13P, 15B, 20D, 26C, 34B,
35L, 51N, 60G, 62E, 65D, 65F, and 90B. It also fixes the seismic word-prompt
travel-time formula and makes discrete-distribution counts and parameter labels
more practical. The collection now has 111 structure families, 230 registered
variants, and 90 three-character sub-branches. See
[DEPTH_BATCH2.md](DEPTH_BATCH2.md).

## Depth Batch 1

Depth Batch 1 is implemented with post-audit corrections and is pending
independent review. It adds 15 L3-first computational sub-branch families (30
variants) across `11`, `15`, `26`, `60`, and `62`, bringing the collection to
94 structure families and 196 registered variants. The audit corrections cover
LU orientation, improper partial fractions, probability ranges, unsolvable
Diophantine gcds, singular quadratic forms, input bounds, and residue
conventions. See [DEPTH_BATCH1.md](DEPTH_BATCH1.md).

## Wave 2 Batch 4

Wave 2 Batch 4 is implemented and pending external review. It completes all
60 mathematical MSC2020 top-level branches with 11 new branches, 3 bridges, and
L3-first verified solution steps. See [WAVE2_BATCH4.md](WAVE2_BATCH4.md).

## Wave 2 Batch 3

Wave 2 Batch 3 is implemented and reviewed. See
[WAVE2_BATCH3.md](WAVE2_BATCH3.md) for Mathematical Biology (`92`), four
high-capacity sibling families, four inverse framings, four error-detection
framings, Batch 2 review fixes, and SQLite smoke results.

## Wave 2 Batch 2

Wave 2 Batch 2 is implemented and reviewed, with its audit follow-up fixes
included in Batch 3. See [WAVE2_BATCH2.md](WAVE2_BATCH2.md) for the 10
specialized mathematical-physics/algebra branches, 3 bridges, and SQLite smoke
results.

## Wave 2 Batch 1

Wave 2 Batch 1 is implemented and reviewed. See
[WAVE2_BATCH1.md](WAVE2_BATCH1.md) for the first 10 specialized top-level
families, 3 bridges (including the first 3-way bridge), verification levels,
and SQLite smoke results.

## Wave 1 Batch 3

Wave 1 Batch 3 is implemented and pending external review. See
[WAVE1_BATCH3.md](WAVE1_BATCH3.md) for the remaining 10 foundational families,
3 bridges, difficulty-depth design, verification levels, and SQLite smoke
results.

## Wave 1 Batch 2

Wave 1 Batch 2 is implemented and pending external review. See
[WAVE1_BATCH2.md](WAVE1_BATCH2.md) for the additional 6 foundational families,
3 bridges, verification levels, and SQLite smoke results.

## Wave 1 Batch 1

Wave 1 Batch 1 is implemented and pending external review. See
[WAVE1_BATCH1.md](WAVE1_BATCH1.md) for the 6 new foundational families, 3
bridges, 2 retrofitted pilots, spec schemas, verification levels, and SQLite
smoke results.

## Pre-Wave-1 Design

The spec-first contract is implemented for the linear-system pilot in
[FRAMING_AND_VERIFICATION.md](FRAMING_AND_VERIFICATION.md). The SQLite persistent
sink and its 1M benchmark are documented in
[PERSISTENT_DEDUP.md](PERSISTENT_DEDUP.md).

## Next Engineering Step

Pause for external review of the multimodal/preset packaging milestone. After
review, run the 10M-candidate memory/recovery benchmark and the first large
release, then continue with Tier 2 natural-language enrichment.
