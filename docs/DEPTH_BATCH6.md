# Depth Batch 6

**Status:** Implemented; pending independent review.

## Scope

Depth Batch 6 adds **15 L3-first structure families**, **30 registered
variants**, and 15 new three-character MSC2020 prefixes, bringing the collection
to **171 structure families, 350 registered variants, and 150 three-character
sub-branches**. Together with all 60 mathematical top-level branches, this
reaches the planned **150-sub-branch milestone**.

Every family has symbolic and word-problem framings sharing
`structure_family`, `seed_scope`, canonical `problem_spec`, `spec_hash`,
structure key, answer, and solution steps. Prompts state the required JSON
keys and conventions without raw construction dictionaries,
unformatted placeholders, or construction-mode spoilers.

## Depth Batch 5 Payload and Wording Fixes

- Quadratic interval-map orbits are now limited to three steps at high
  difficulty, while longer 6–10-step orbits use compact tent-map dynamics.
  Across 100 difficulty-10 samples, the largest answer was 369 characters and
  every rational was at most 60 characters. The family retains 12,866
  distinct keys in a 30,000-draw probe.
- Finite-category inputs now include an explicit bounded
  `composition_queries` list of 6–8 composable pairs instead of requiring the
  full composition table. At difficulty 10, sampled answers stayed below
  3.9 KB and combined solution steps below 4.0 KB. The family produced 10,000
  distinct keys in a 10,000-draw probe.
- Reflection-isometry word prompts now say "normal vector" rather than
  "unit-normal direction".
- Monomial-ideal word prompts now capitalize "Write x^a" after the sentence
  boundary.

Regression tests cover all four fixes. The six affected Batch 5 variants
passed 1,000-sample self-tests.

## L3-First Contract

- Every row has non-empty canonical JSON `solution_steps`.
- Correct steps return `L3_STEPS_SYMBOLIC`; `steps=None` returns
  `L2_ANSWER_SYMBOLIC`.
- Corrupting any step, deleting/reordering steps, or appending an unverified
  step fails.
- Stored rows and RLVR round-trips preserve the L3 contract.
- Verifier modules contain no `eval(...)` or `sp.sympify(...)`.

## New Families

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Computational number theory | 11Y11 | Modular exponentiation traces, odd-part decomposition, Miller–Rabin witnesses | exact square-and-multiply and strong-pseudoprime checks |
| Polynomial interpolation | 13B25 | Lagrange coefficients, query values, residuals | independent Vandermonde solve and evaluation |
| Finite cyclic modules | 16D25 | Generated submodules, element orders, kernels/images | gcd formulas and rank–nullity check |
| Affine groups | 20E22 | Affine composition, inverse, order, point actions | direct modular affine iteration |
| Multivariate Taylor/Hessian | 26E05 | Gradients, Hessians, critical-point classification | exact partial derivatives and invariant rules |
| Measure-preserving finite maps | 28D05 | Preimage invariance and Birkhoff averages | exact pushforward measures and orbit sums |
| Delay differential equations | 34K06 | Method-of-steps polynomial solutions and residuals | exact integration, continuity, and substitution |
| Cesàro summability | 40C05 | Partial sums, Cesàro means, periodic limit | exact averages and period-mean identity |
| 2D trigonometric Fourier series | 42B05 | Fourier modes, inner products, Parseval energy | exact mode orthogonality and canonical sums |
| Special linear operators | 47B15 | Adjoints, commutators, projection defects, projections | exact matrix products and defect checks |
| Projective plane PG(2,F_p) | 51A20 | Homogeneous coordinates, lines, intersections, incidence | exact cross products and modular normalization |
| Finite metric spaces | 54E35 | Metric axioms, diameter, eccentricity, radius, balls | exhaustive triangle and distance-query checks |
| Elliptic finite differences | 65N06 | Five-point stencil, discrete Poisson solve, residuals | independent sparse linear solve and substitution |
| Hamiltonian mechanics | 70H05 | Canonical equations, Poisson brackets, conservation | exact polynomial differentiation and bracket checks |
| Quantum perturbation theory | 81Q15 | First/second-order energy shifts and total shift | exact off-diagonal energy-denominator sums |

## High-Capacity Structure Probes

Seeded difficulty-10 probes used the symbolic variant. Every new family
produced **10,000 distinct canonical structure keys in 10,000 draws**.

| Family | Distinct keys / 10,000 draws |
|---|---:|
| Computational number theory | 10,000 |
| Polynomial interpolation | 10,000 |
| Finite cyclic modules | 10,000 |
| Affine groups | 10,000 |
| Multivariate Taylor/Hessian | 10,000 |
| Measure-preserving finite maps | 10,000 |
| Delay differential equations | 10,000 |
| Cesàro summability | 10,000 |
| 2D trigonometric Fourier series | 10,000 |
| Special linear operators | 10,000 |
| Projective plane PG(2,F_p) | 10,000 |
| Finite metric spaces | 10,000 |
| Elliptic finite differences | 10,000 |
| Hamiltonian mechanics | 10,000 |
| Quantum perturbation theory | 10,000 |

The default pytest capacity probes use 150 symbolic-family draws. Larger
probes stay outside the default suite.

## Validation

- Ruff formatting and lint: all checks pass.
- Full synchronous pytest: **3,501 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **30 new variants**
  and the six modified Batch 5 payload/wording variants pass
  generated-answer, mutant-answer, corrupted-step, and extra-step checks
  (**36,000 samples**).
- New tests cover framing/spec/answer/step parity, split assignment, L2
  fallback, L3 verification, every intermediate step, extra-step rejection,
  RLVR round-trips, all 15 new MSC codes, high-capacity structures, registry
  counts, anti-spoiler prompts, global placeholder detection, compact
  interval-map and category payloads, and hand-solved mathematical
  regressions for every new family.
- The package builds successfully.

## SQLite Smoke Generation

A temporary, uncommitted SQLite run attempted 100 rows per framing (200 per
family, 3,000 total). Every attempt verified; **2,961 rows** were written, all
at `L3_STEPS_SYMBOLIC`. Rejections were exact- or near-duplicate dedup
rejections, not verifier failures. The saturation window was not reached.

| Family | Written / attempted | Unique-structure rate | Rejections | Time |
|---|---:|---:|---|---:|
| Computational number theory | 200/200 | 0.500 | none | 0.555 s |
| Polynomial interpolation | 200/200 | 0.500 | none | 0.375 s |
| Finite cyclic modules | 200/200 | 0.500 | none | 0.238 s |
| Affine groups | 200/200 | 0.500 | none | 0.253 s |
| Multivariate Taylor/Hessian | 198/200 | 0.495 | 2 exact duplicate | 0.316 s |
| Measure-preserving finite maps | 200/200 | 0.500 | none | 0.641 s |
| Delay differential equations | 200/200 | 0.500 | none | 0.466 s |
| Cesàro summability | 196/200 | 0.490 | 4 exact duplicate | 0.291 s |
| 2D trigonometric Fourier series | 168/200 | 0.500 | 32 near-duplicate | 0.442 s |
| Special linear operators | 200/200 | 0.500 | none | 0.368 s |
| Projective plane PG(2,F_p) | 200/200 | 0.500 | none | 0.309 s |
| Finite metric spaces | 200/200 | 0.500 | none | 0.373 s |
| Elliptic finite differences | 200/200 | 0.500 | none | 0.514 s |
| Hamiltonian mechanics | 199/200 | 0.500 | 1 near-duplicate | 0.469 s |
| Quantum perturbation theory | 200/200 | 0.500 | none | 0.316 s |

Temporary SQLite databases, manifests, and Parquet shards were deleted after
the run. Raw metrics remain outside the repository at
`<temp>/opencode\depth_batch6_smoke.json`.

## Next Step

Pause for independent review of Depth Batch 6. After review, begin the L3
upgrade pass on the remaining older L2-only families.
