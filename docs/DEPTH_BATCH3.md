# Depth Batch 3

**Status:** Implemented; pending independent review.

## Scope

Depth Batch 3 adds **15 L3-first structure families**, **30 registered
variants**, and 15 new three-character MSC2020 prefixes, bringing the collection
to **126 structure families, 260 registered variants, and 105 three-character
sub-branches**.

Every family has symbolic and word-problem framings sharing
`structure_family`, `seed_scope`, canonical `problem_spec`, `spec_hash`,
structure key, answer, and solution steps. Prompts are self-contained and state
JSON keys, orderings, and conventions.

## Depth Batch 2 Quick Polish

- Biased gambler's-ruin walks (`p != 1/2`) now use `N <= 18` and probability
  denominators at most 20. Fair walks retain larger `N` because their closed
  forms stay compact. The biased construction alone has 19,152 parameter
  combinations at difficulty 10.
- Bivariate resultants reject generated `f,g` pairs that are scalar multiples,
  including identical polynomials. Shared-factor univariate cases use distinct
  cofactors.
- Order-statistic tasks scale the minimum draw count with difficulty and use
  `the order statistic X_(k) with k = ...` instead of malformed ordinals.
- Green-function evaluations use interior points `0 < x,s < L` whenever
  available.
- Point-line prompts render signed coefficients cleanly, for example
  `-25*x - 13*y + 15 = 0`.

All five modified families passed 1,000-sample self-tests and targeted
regressions.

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
| Finite model theory | 03C13 | Bounded quantifier satisfaction and witness counts | exhaustive relation semantics |
| Finite lattices | 06B05 | Atoms, join-irreducibles, complements, modularity/distributivity | order-derived join/meet tables and triple laws |
| Smith normal form | 11C20 | Determinantal divisors, invariant factors, unimodularity | exact minor gcds and determinant checks |
| Elliptic curves | 11G05 | Point enumeration, addition, scalar multiplication, Hasse bounds | independent group-law formulas |
| Field extensions | 12F10 | Minimal polynomials, degree, trace, norm, inverse | multiplication matrices and exact linear algebra |
| Curve intersections | 14Q05 | Rational intersections, multiplicities, Bézout degrees | exact resultants/differences and curve substitution |
| Character theory | 20C15 | Character norms and multiplicity decomposition | class data, orthogonality, and reconstruction |
| Möbius transformations | 30C15 | Composition, inverse, fixed points, cross-ratio preservation | exact rational matrices and substitution |
| Planar ODEs | 34C05 | Fixed points, Jacobian invariants, stability classification | exact trace/determinant/discriminant rules |
| Elliptic PDEs | 35J05 | Harmonic/Poisson polynomial residuals and boundary values | exact Laplacian and evaluation checks |
| Haar wavelets | 42C05 | Multilevel decomposition, reconstruction, Parseval energy | exact rational averages/details |
| Lattice polytopes | 52B20 | Pick counts and Ehrhart dilations | exact hull, gcd boundary, and area identities |
| Riemannian metrics | 53C20 | Metric inverse and Christoffel symbols | exact polynomial differentiation |
| Multivariate statistics | 62H20 | Mean, covariance, squared correlation, total variance | exact centered products |
| Numerical ODEs | 65L05 | Euler/Heun trajectories and global errors | exact polynomial analytic solution and recurrence residuals |

## High-Capacity Structure Probes

Each family has a construction space exceeding 10,000 structures. Seeded
difficulty-10 probes used the symbolic variant. Duplicate keys in finite
samples are birthday collisions or lower-dimensional strata, not a 10,000
instance ceiling.

| Family | Distinct keys / draws |
|---|---:|
| Finite model theory | 10,000 / 10,000 |
| Finite lattices | 8,898 / 10,000 |
| Smith normal form | 10,000 / 10,000 |
| Elliptic curves | 9,986 / 10,000 |
| Field extensions | 8,663 / 10,000 |
| Curve intersections | 10,000 / 10,000 |
| Character theory | 9,035 / 10,000 |
| Möbius transformations | 10,000 / 10,000 |
| Planar ODEs | 10,000 / 10,000 |
| Elliptic PDEs | 10,000 / 10,000 |
| Haar wavelets | 10,000 / 10,000 |
| Lattice polytopes | 4,389 / 10,000 |
| Riemannian metrics | 9,877 / 10,000 |
| Multivariate statistics | 10,000 / 10,000 |
| Numerical ODEs | 10,000 / 10,000 |

The default pytest capacity probes use 150 symbolic-family draws. Larger
probes stay outside the default suite.

Two finite-sample counts need interpretation:

- Character-theory tensor keys use the complete character-value tuple, so
  different action pairs that yield the same character problem intentionally
  share a key. The 9,035 count is canonical problem diversity, not a
  construction ceiling.
- Lattice polytopes have three strata. At difficulty 10, rectangles and right
  triangles each have 529 possible parameter pairs and were fully covered in
  this probe; the convex-hull stratum produced 3,331 distinct point tuples.
  The observed total is therefore `529 + 529 + 3,331 = 4,389`, while the hull
  construction space itself is much larger than 10,000.

A follow-up 30,000-draw seed-2029 probe confirmed more than 10,000 distinct
canonical keys for every family below that mark in the table: finite lattices
22,842; elliptic curves 29,882; field extensions 24,639; character theory
26,467; lattice polytopes 11,142; and Riemannian metrics 29,000.

## Validation

- Ruff formatting and lint: all checks pass.
- Full synchronous pytest: **2,338 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **30 new variants**
  and the ten modified polish variants pass generated-answer, mutant-answer,
  corrupted-step, and extra-step checks (**40,000 samples**).
- New tests cover framing/spec/answer/step parity, split assignment, L2
  fallback, L3 verification, every intermediate step, extra-step rejection,
  RLVR round-trips, all 15 new MSC codes, high-capacity structures, registry
  counts, and targeted exact-value regressions for every new family.
- The package builds successfully.

## SQLite Smoke Generation

A temporary, uncommitted SQLite run attempted 100 rows per framing (200 per
family, 4,000 total including the five polish families) with the default
saturation configuration. Every attempt verified; **3,433 rows** were written,
all at `L3_STEPS_SYMBOLIC`. Rejections were exact- or near-duplicate dedup
rejections, not verifier failures. The saturation window was not reached.

| Family | Written / attempted | Unique-structure rate | Rejections | Time |
|---|---:|---:|---|---:|
| Gambler's ruin (polish) | 200/200 | 0.500 | none | 0.502 s |
| Resultant membership (polish) | 200/200 | 0.500 | none | 1.312 s |
| Distribution/contingency (polish) | 200/200 | 0.500 | none | 0.283 s |
| BVP/Green functions (polish) | 200/200 | 0.500 | none | 0.346 s |
| Circle geometry (polish) | 200/200 | 0.500 | none | 0.190 s |
| Finite model theory | 187/200 | 0.495 | 2 exact, 11 near-duplicate | 0.436 s |
| Finite lattices | 132/200 | 0.485 | 4 exact, 64 near-duplicate | 0.633 s |
| Smith normal form | 157/200 | 0.500 | 43 near-duplicate | 0.917 s |
| Elliptic curves | 184/200 | 0.500 | 16 near-duplicate | 0.462 s |
| Field extensions | 161/200 | 0.495 | 1 exact, 38 near-duplicate | 0.989 s |
| Curve intersections | 171/200 | 0.500 | 29 near-duplicate | 0.578 s |
| Character theory | 78/200 | 0.255 | 71 exact, 40 near-duplicate, 11 framing-cap | 3.610 s |
| Möbius transformations | 148/200 | 0.500 | 52 near-duplicate | 0.574 s |
| Planar ODEs | 123/200 | 0.500 | 77 near-duplicate | 0.535 s |
| Elliptic PDEs | 134/200 | 0.500 | 66 near-duplicate | 1.725 s |
| Haar wavelets | 200/200 | 0.500 | none | 0.318 s |
| Lattice polytopes | 190/200 | 0.475 | 10 exact duplicate | 0.202 s |
| Riemannian metrics | 200/200 | 0.500 | none | 0.368 s |
| Multivariate statistics | 168/200 | 0.500 | 32 near-duplicate | 0.546 s |
| Numerical ODEs | 200/200 | 0.500 | none | 0.489 s |

The 0.5 maximum unique-structure rate in this two-framing setup reflects the
intentional sharing of each structure between symbolic and word-problem
framings. Temporary SQLite databases, manifests, and Parquet shards were
deleted after the run. Raw metrics remain outside the repository at
`<temp>/opencode\depth_batch3_smoke.json`.

## Next Step

Pause for independent review of Depth Batch 3 and the quick-polish fixes.
Continue with further L3-first sub-branch depth batches after review.