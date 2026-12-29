# Depth Batch 1

**Status:** Implemented with post-audit corrections; pending independent review.

## Scope

This first post-milestone depth batch adds **15 L3-first structure families**,
**30 registered variants**, and **15 computational MSC2020 sub-branches** across
number theory (`11`), linear algebra (`15`), single/multivariable calculus
(`26`), probability (`60`), and statistics (`62`). The collection now has
**94 structure families and 196 registered variants** while retaining all
**60/60 mathematical top-level MSC2020 branches**.

Each family has a symbolic framing and a word-problem framing. Framings share
`structure_family`, `seed_scope`, canonical `problem_spec`, `spec_hash`,
structure key, answer, and solution steps. All prompts are self-contained and
state the requested JSON fields, ordering, and mathematical conventions.

## L3-First Contract

- Every generated row carries non-empty canonical JSON `solution_steps`.
- Correct steps return `L3_STEPS_SYMBOLIC` with `answer_verified`,
  `steps_parsed`, and `steps_verified` checks.
- Omitting steps (`steps=None`) returns `L2_ANSWER_SYMBOLIC`.
- Corrupting any intermediate step, deleting or reordering steps, or appending
  an unverified step fails verification.
- Stored rows and RLVR round-trips preserve the exact answer and step contract.
- Verifier modules use no `eval(...)` or `sp.sympify(...)`.

## Post-Audit Review Fixes

The independent code audit produced regression tests and the following fixes:

- **Doolittle LU:** upper rows now use `U[i][j] = A[i][j] - ...` rather than
  transposed input entries, so nonsymmetric generated matrices satisfy `L*U=A`.
- **Improper partial fractions:** the polynomial field is now the integral of
  the polynomial quotient, with exact rational coefficients. A problem-specific
  exact derivative reconstruction replaces the old constant
  `derivative_check=True` step.
- **Bayes likelihoods:** generated likelihoods are now probabilities in
  `[0,1]`; verifiers reject out-of-range likelihoods and zero-denominator
  posteriors. Word prompts state sampling without replacement and conditional
  independence.
- **Linear Diophantine equations:** unsolvable instances preserve the actual
  gcd and use zero placeholders only for the particular solution and step
  vector.
- **Quadratic forms:** all advertised classes are now generated and verified,
  including positive/negative semidefinite and zero. Exact congruence
  diagonalization permits symmetric permutations and two-by-two congruence
  pivots; the verifier independently checks inertia against characteristic-
  polynomial real roots. The prompt specifies the canonical left-to-right
  pivot/elimination convention so `ldl_diagonal` has a unique exact answer.
- **Input hardening:** integer-matrix inverse rejects rational entries instead
  of truncating them; zero limit polynomials are rejected before multiplicity
  loops; Jacobi mode requires an odd composite modulus; arithmetic divisor
  entries must be non-boolean integers.
- **Bounded verification:** probability, distribution, residue, and polynomial
  inputs now have explicit practical bounds to prevent excessive exact
  computation.
- **Residue conventions:** Legendre mode uses `is_residue = (jacobi == 1)`
  while still returning all roots; composite Jacobi mode explicitly labels
  `is_residue=false` and `roots=[]` as placeholders.

## New Computational Sub-Branches
|---|---|---|---|
| Linear Diophantine equations | 11A05 | gcd, solvability, a particular solution, and the homogeneous integer-solution family | exact Bezout arithmetic and normalized parameterization |
| Quadratic residues | 11A15 | Jacobi symbol, gcd, residue status, and square roots under supported moduli | independent residue enumeration and symbol arithmetic |
| Arithmetic functions | 11A25 | Euler phi, divisor count/sum, Mobius, and Mobius-inversion values | bounded factorization and multiplicative formulas |
| Pell equations | 11D09 | fundamental solution, a generated higher solution, and its modular reduction | exact Pell identity and exponentiation |
| Matrix inverse/adjugate | 15A09 | determinant, adjugate, and inverse of nonsingular integer matrices | exact cofactor/adjugate identities |
| Determinant/LU | 15A15 | determinant and an LU factorization | exact reconstruction and triangular checks |
| QR and Cholesky | 15A23 | orthogonal QR factors and a Cholesky factor | exact orthogonality and reconstruction identities |
| Quadratic-form signature | 15A63 | characteristic polynomial, eigenvalues, inertia, rank, and signature | exact spectral/inertia reconstruction |
| Partial fractions | 26A09 | polynomial part, logarithms, and constants from distinct linear factors | exact integration-derivative reconstruction |
| Taylor/removable limits | 26A24 | Maclaurin coefficients or removable-singularity order and limit | direct coefficient formulas and exact polynomial division |
| Multiple integrals | 26B15 | polynomial moments over rectangles and triangles | independent exact iterated integration |
| Green/flux integrals | 26B20 | circulation and outward flux for planar polynomial fields | Green's theorem and exact polynomial integration |
| Hypergeometric/Bayes | 60C05 | hypergeometric probability, expected marked count, and two-evidence posterior | exact combinatorial probability and Bayes arithmetic |
| Discrete distributions | 60E05 | binomial, geometric, or negative-binomial probability, mean, and variance | exact distribution formulas |
| OLS regression | 62J05 | intercept, slope, ordered residuals, and R-squared | exact normal equations and residual identities |

## Mathematical Depth by Difficulty

| Branch | Depth increase |
|---|---|
| `11` | Larger coefficients and moduli, more residue modes, greater factorization ranges, and higher Pell powers |
| `15` | Larger matrices, denser exact factors, larger adjugates, and broader quadratic forms |
| `26` | More partial-fraction terms, higher Taylor order, larger polynomial integrals, and richer planar fields |
| `60` | Larger populations and samples, wider rational probabilities, and all three supported distribution modes |
| `62` | More observations and wider coordinate ranges with exact rational regression outputs |

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Linear Diophantine | `linear_diophantine:a=...:b=...:c=...` |
| Quadratic residue | `quadratic_residue:mode=...:n=...:a=...` |
| Arithmetic functions | `arithmetic_functions:n=...:sums=...` |
| Pell equation | `pell:D=...:power=...:modulus=...` |
| Matrix inverse/adjugate | `matrix_inverse_adjugate:A=...` |
| Determinant/LU | `determinant_lu:A=...` |
| QR/Cholesky | `qr_cholesky:spd=...:qr=...` |
| Quadratic-form signature | `quadratic_form_signature:A=...` |
| Partial fractions | `partial_fractions:numerator=...:roots=...` |
| Taylor/limit | `taylor_limit:mode=...:inputs=...` |
| Multiple integral | `multiple_integral:mode=...:region=...:terms=...` |
| Green/flux | `green_flux:P=...:Q=...:G3=...:x=...:y=...` |
| Hypergeometric/Bayes | `hypergeometric_bayes:N=...:K=...:n=...:k=...:prior=...:a=...:b=...` |
| Discrete distribution | `discrete_distribution:parameters=...` |
| OLS regression | `ols_regression:points=...` |

The two framings of a family intentionally share the same structure key and
hash. Framing diversity therefore does not create false train/test structural
separation.

## High-Capacity Structure Probes

Every family has a construction space larger than 10,000 structures. Seeded
difficulty-10 probes used the symbolic variant of each family with 10,000
draws. Duplicate keys in these finite samples are birthday collisions, not a
10,000-instance template ceiling. The quadratic-form family intentionally
includes a single all-zero matrix structure and lower-dimensional semidefinite
strata, which produce additional repeated keys in finite samples. A 20,000-draw
quadratic-form probe produced 17,274 distinct keys; all other families used
10,000 draws.

| Family | Distinct keys / draws |
|---|---:|
| Linear Diophantine | 9,981 / 10,000 |
| Quadratic residue | 9,981 / 10,000 |
| Arithmetic functions | 10,000 / 10,000 |
| Pell equation | 9,991 / 10,000 |
| Matrix inverse/adjugate | 10,000 / 10,000 |
| Determinant/LU | 10,000 / 10,000 |
| QR/Cholesky | 10,000 / 10,000 |
| Quadratic-form signature | 17,274 / 20,000 |
| Partial fractions | 10,000 / 10,000 |
| Taylor/removable limit | 10,000 / 10,000 |
| Multiple integral | 10,000 / 10,000 |
| Green/flux | 10,000 / 10,000 |
| Hypergeometric/Bayes | 10,000 / 10,000 |
| Discrete distribution | 9,507 / 10,000 |
| OLS regression | 10,000 / 10,000 |

The default pytest high-capacity probe uses 150 draws per symbolic variant;
larger probes stay outside the default suite so routine testing remains fast.

## Validation

- Ruff: all source and test checks pass.
- Full synchronous pytest: **1,682 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **30 new variants**
  pass generated-answer, mutant-answer, corrupted-step, and extra-step checks
  (**30,000 samples**), including the post-audit corrections.
- Combined with earlier batch validation, every one of the **196 registered
  variants** has completed a 1,000-sample self-test.
- New tests cover L2 fallback, L3 verification, every intermediate step,
  extra-step rejection, RLVR round-trips, framing/split parity, sub-branch MSC
  codes, high-capacity structure spaces, and registry counts.
- The package builds successfully.

## Post-Batch Quick Fixes

The seismic word prompt now uses the corrected travel-time formula, and the
60E05 discrete-distribution family now keeps counts at or below 25, labels the
negative-binomial parameter `successes`, and uses reduced probabilities with
denominators at most 100. The revised discrete-distribution construction still
has more than 10,000 possible structures; the finite-sample probe above shows
9,507 distinct keys in 10,000 draws. See
[DEPTH_BATCH2.md](DEPTH_BATCH2.md) for the shared validation.

## SQLite Smoke Generation

A temporary, uncommitted SQLite run attempted 100 rows per framing (200 per
family, 3,000 total) with the default saturation configuration. Every attempt
verified; **2,924 rows** were written, all at `L3_STEPS_SYMBOLIC`. All rejected
attempts were exact- or near-duplicate dedup rejections, not verifier failures.
The saturation window was not reached.

| Family | Written / attempted | Unique-structure rate | Rejections | Time |
|---|---:|---:|---|---:|
| Linear Diophantine | 200/200 | 0.500 | none | 0.483 s |
| Quadratic residue | 200/200 | 0.500 | none | 0.236 s |
| Arithmetic functions | 165/200 | 0.500 | 35 near-duplicate | 0.441 s |
| Pell equation | 200/200 | 0.500 | none | 0.181 s |
| Matrix inverse/adjugate | 200/200 | 0.500 | none | 0.546 s |
| Determinant/LU | 200/200 | 0.500 | none | 0.265 s |
| QR/Cholesky | 198/200 | 0.500 | 2 near-duplicate | 0.376 s |
| Quadratic-form signature | 178/200 | 0.445 | 22 exact duplicate | 0.767 s |
| Partial fractions | 200/200 | 0.500 | none | 3.696 s |
| Taylor/removable limit | 198/200 | 0.495 | 2 exact duplicate | 5.465 s |
| Multiple integral | 199/200 | 0.500 | 1 near-duplicate | 0.298 s |
| Green/flux | 186/200 | 0.500 | 14 near-duplicate | 0.588 s |
| Hypergeometric/Bayes | 200/200 | 0.500 | none | 0.287 s |
| Discrete distribution | 200/200 | 0.500 | none | 0.211 s |
| OLS regression | 200/200 | 0.500 | none | 0.264 s |

The 0.5 maximum unique-structure rate for most families in this two-framing
setup reflects the intentional sharing of each structure between symbolic and
word-problem framings. Quadratic forms have a lower 0.445 rate because the
zero-matrix structure and other exact collisions can repeat within 200
attempts. Temporary SQLite databases, manifests, and Parquet shards were
deleted after the run. Raw metrics remain outside the repository at
`<temp>/opencode\depth_batch1_smoke.json`.

## Next Step

Pause for independent review of Wave 2 Batch 4 and Depth Batch 1. Subsequent
depth batches should continue the same L3-first pattern across additional
computational MSC2020 sub-branches.