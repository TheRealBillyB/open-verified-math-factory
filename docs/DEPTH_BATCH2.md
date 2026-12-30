# Depth Batch 2

**Status:** Implemented; pending independent review.

## Scope

Depth Batch 2 adds **17 L3-first structure families**, **34 registered
variants**, and the requested 16 three-character MSC2020 sub-branches. One
listed prefix (`05C`) was already represented by the existing `05C50` bridge,
so a 17th family in `05D` is included to reach the requested milestone without
miscounting duplicates. The collection now has **111 structure families and
230 registered variants**, with **90 three-character sub-branches
represented**.

Each family has symbolic and word-problem framings that share
`structure_family`, `seed_scope`, canonical `problem_spec`, `spec_hash`,
structure key, answer, and solution steps. Prompts are self-contained and state
their JSON keys, orderings, and mathematical conventions.

## Pre-Batch Quick Fixes

- `msc86_seismic_ray_word_v1` now states the corrected travel-time contribution
  `h_i/(v_i^2*q_i)`. A regression test checks both framings for `v_i^2`.
- `msc60_discrete_distribution` now keeps trial/sample counts at 25 or below,
  uses varied reduced fractions with denominators at most 100, and labels the
  negative-binomial parameter `successes` rather than `failures`. Exact
  probabilities stay readable while the construction space remains above
  10,000 structures. Both affected variants and both seismic variants passed
  1,000-sample self-tests.

## L3-First Contract

- Every row has non-empty canonical JSON `solution_steps`.
- Correct steps return `L3_STEPS_SYMBOLIC`; `steps=None` returns
  `L2_ANSWER_SYMBOLIC`.
- Corrupting any step, deleting/reordering steps, or appending an unverified
  step fails. Network-flow witnesses are validated semantically, so any valid
  maximum flow is accepted while capacity, conservation, source/sink value,
  edge order, and the witness/answer binding are still enforced.
- Stored rows and RLVR round-trips preserve the L3 contract.
- Verifier modules contain no `eval(...)` or `sp.sympify(...)`.

## New Families

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Design completion | 05B05 | BIBD parameter completion, Latin-square completion, and magic-square checks | exact combinatorial identities and line checks |
| Turan graphs | 05D05 | Balanced complete multipartite partitions, edge counts, independence/clique/chromatic numbers | exact part-size formulas and canonical vertex order |
| Graph spanning paths | 05C05 | Spanning-tree counts and weighted shortest paths | Kirchhoff determinant and Floyd–Warshall distances |
| Modular sequences | 11B39 | Generalized Lucas sequences, matrix powers, and Pisano periods | exact modular recurrences and cycle checks |
| Multiplicative functions | 11N37 | Factorization, smooth counts, and interval Chebyshev term encodings | exact factorization and independent sieve enumeration |
| Resultant membership | 13P05 | Univariate/bivariate resultants, common roots, and ideal membership | prompt-defined Sylvester determinant, gcd, and remainder checks |
| Special matrices | 15B05 | Circulant, Toeplitz, and tridiagonal determinants, inverses, traces, and rational spectra | exact characteristic polynomials and matrix identities |
| Finite group invariants | 20D05 | Orders, centers, conjugacy classes, subgroups, and marked elements in cyclic/dihedral/product groups | closed-form invariants with brute-force checks on small groups |
| Sturm root counts | 26C10 | Sturm chains and exact real-root counts in open intervals | exact sign variations and independent polynomial-root checks |
| BVP/Green functions | 34B05 | Polynomial boundary-value solutions and piecewise Green evaluations | ODE residual, boundary values, and Green integral identities |
| d'Alembert waves | 35L15 | Exact polynomial wave solutions | PDE residual and both initial-condition checks |
| Circle geometry | 51N20 | Line/circle intersections, circle/circle radical axes, and point-line distances | exact rational coordinate formulas |
| Gambler's ruin | 60G40 | Absorption probabilities and expected stopping times | exact difference equations and boundary conditions |
| Distribution/contingency | 62E10 | Discrete order statistics and Pearson chi-square values | exact binomial sums and table margins |
| Quadrature error | 65D30 | Composite trapezoid/Simpson approximations and signed errors | exact polynomial integration |
| Iterative linear solver | 65F10 | Jacobi/Gauss–Seidel iterates, spectral radii, and Frobenius norms | exact rational iteration and block-spectral checks |
| Network flow | 90B10 | Integral max flow and canonical minimum cut | independent Dinic max-flow, capacity/conservation, and cut witness |

## Implementation Review Fixes

- The 13P resultant is the determinant of the prompt-specified Sylvester
  matrix. SymPy's resultant is used only as a computational shortcut after an
  exact evaluation reconciles its sign with that determinant, including the
  large-bivariate-matrix case.
- The 15B structure key is built from the canonical mode and matrix, not from
  unused generation metadata, preventing equivalent tasks from evading dedup.
- The 11N Chebyshev task uses exact prime-power term encodings over an integer
  interval, with ordered terms and explicit `c_p > 0` conventions. The
  `prime_sieve` L3 step includes every prime base used by the next step.
- The 11B sequence prompt maps `U_n` to `x_n_mod` and `V_n` to `L_n_mod`.
- BIBD validation rejects unhashable/malformed `missing_parameter` values
  cleanly, and the word prompt defines `r` as replication for a fixed
  volunteer.
- The 65F verifier bounds block parameters and computes spectral radii from
  its 2x2 diagonal blocks, avoiding large multi-block rational-root searches.
- The 90B verifier accepts any valid maximum-flow witness but requires the
  submitted `flow_witness` step to match the submitted answer.

## High-Capacity Structure Probes

Each family has a construction space exceeding 10,000 structures. Seeded
difficulty-10 probes used the symbolic variant. Duplicate keys in finite
samples are birthday collisions or lower-dimensional strata, not a 10,000
instance ceiling.

| Family | Distinct keys / draws |
|---|---:|
| Design completion | 9,442 / 10,000 |
| Turan graphs | 8,747 / 10,000 |
| Graph spanning paths | 9,986 / 10,000 |
| Modular sequences | 10,000 / 10,000 |
| Multiplicative functions | 9,928 / 10,000 |
| Resultant membership | 10,000 / 10,000 |
| Special matrices | 9,990 / 10,000 |
| Finite group invariants | 9,992 / 10,000 |
| Sturm root counts | 10,000 / 10,000 |
| BVP/Green functions | 10,000 / 10,000 |
| d'Alembert waves | 10,000 / 10,000 |
| Circle geometry | 9,090 / 10,000 |
| Gambler's ruin | 6,664 / 10,000 |
| Distribution/contingency | 9,888 / 10,000 |
| Quadrature error | 10,000 / 10,000 |
| Iterative linear solver | 10,000 / 10,000 |
| Network flow | 10,000 / 10,000 |

The default pytest capacity probes use 150 symbolic-family draws. Larger
probes stay outside the default suite. The biased gambler's-ruin construction
alone has 19,152 parameter combinations at difficulty 10 before fair walks are
included, so its smaller finite-sample distinct count is not a capacity limit.

## Validation

- Ruff formatting and lint: all checks pass.
- Full synchronous pytest: **2,032 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **34 new variants**
  and the four quick-fix variants (38 total) pass generated-answer,
  mutant-answer, corrupted-step, and extra-step checks (**38,000 samples**).
- New tests cover framing/spec/answer/step parity, split assignment, L2
  fallback, L3 verification, every intermediate step, extra-step rejection,
  RLVR round-trips, all 16 new MSC codes, high-capacity structures, registry
  counts, and targeted exact-value regressions for every new family.
- The package builds successfully.

## Post-Review Quick Polish

- Biased gambler's-ruin walks (`p != 1/2`) are capped at `N <= 18` with
  probability denominators at most 20, keeping exact rationals readable. Fair
  walks retain larger `N` because their closed forms stay compact.
- Bivariate resultants are regenerated whenever `f` and `g` would be scalar
  multiples, eliminating trivial identical-polynomial cases.
- Order-statistic tasks use at least five draws at difficulty 10 (and at least
  two from difficulty 2 onward); word prompts use `the order statistic X_(k)
  with k = ...` rather than malformed ordinals.
- Green-function evaluations use interior points `0 < x,s < L` whenever the
  interval has interior lattice points.
- Point-line prompts format signed coefficients as `-25*x - 13*y + 15 = 0`
  rather than `... + -13*y ...`.

Regression tests cover each case. See [DEPTH_BATCH3.md](DEPTH_BATCH3.md) for the
combined validation run.

## SQLite Smoke Generation

A temporary, uncommitted SQLite run attempted 100 rows per framing (200 per
family, 3,400 total) with the default saturation configuration. Every attempt
verified; **3,351 rows** were written, all at `L3_STEPS_SYMBOLIC`. Rejections
were exact- or near-duplicate dedup rejections, not verifier failures. The
saturation window was not reached.

| Family | Written / attempted | Unique-structure rate | Rejections | Time |
|---|---:|---:|---|---:|
| Design completion | 192/200 | 0.480 | 8 exact duplicate | 0.466 s |
| Turan graphs | 178/200 | 0.445 | 22 exact duplicate | 0.189 s |
| Graph spanning paths | 200/200 | 0.500 | none | 0.367 s |
| Modular sequences | 198/200 | 0.495 | 2 exact duplicate | 0.314 s |
| Multiplicative functions | 200/200 | 0.500 | none | 0.350 s |
| Resultant membership | 200/200 | 0.500 | none | 1.140 s |
| Special matrices | 200/200 | 0.500 | none | 0.755 s |
| Finite group invariants | 200/200 | 0.500 | none | 0.426 s |
| Sturm root counts | 200/200 | 0.500 | none | 0.441 s |
| BVP/Green functions | 200/200 | 0.500 | none | 0.344 s |
| d'Alembert waves | 200/200 | 0.500 | none | 0.712 s |
| Circle geometry | 200/200 | 0.500 | none | 0.199 s |
| Gambler's ruin | 200/200 | 0.500 | none | 0.840 s |
| Distribution/contingency | 200/200 | 0.500 | none | 0.296 s |
| Quadrature error | 200/200 | 0.500 | none | 0.355 s |
| Iterative linear solver | 198/200 | 0.500 | 2 near-duplicate | 0.808 s |
| Network flow | 185/200 | 0.500 | 15 near-duplicate | 0.330 s |

The 0.5 maximum unique-structure rate in this two-framing setup reflects the
intentional sharing of each structure between symbolic and word-problem
framings. Lower rates for design completion and Turan graphs reflect repeated
small structures at low difficulties. Temporary SQLite databases, manifests,
and Parquet shards were deleted after the run. Raw metrics remain outside the repository at
`<temp>/opencode\depth_batch2_smoke.json`.

## Next Step

Pause for independent review of Depth Batch 2 and the two quick fixes. Continue
with further L3-first sub-branch depth batches after review.