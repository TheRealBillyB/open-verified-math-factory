# Wave 2 — Batch 4

**Status:** Implemented with post-audit physics/orientation fixes; pending
external review.

## Milestone

Wave 2 Batch 4 completes the **60 / 60 mathematical MSC2020 top-level
branches** (all classes except meta classes `00`, `01`, and `97`). It adds the
final 11 branches, three cross-branch bridges, and 28 new framings. The
collection now has **79 structure families and 166 registered variants**.

All 14 new families are **L3-first**: every generated row carries canonical
JSON solution steps, and the independent verifier checks the answer plus every
intermediate step. The two inverse framings with the JSON-null rendering fix
also remain in the validation set.

## L3-First Contract

- `solution_steps` is a non-empty tuple of canonical JSON objects with a `step`
  operation name and typed values.
- Supplying the correct steps returns `L3_STEPS_SYMBOLIC` with checks
  `answer_verified`, `steps_parsed`, and `steps_verified`.
- Supplying `steps=None` returns `L2_ANSWER_SYMBOLIC`.
- Replacing any intermediate step, deleting a step, reordering steps, or
  appending an unverified step fails cleanly.
- Word-problem framings share the same `problem_spec`, answer, structure key,
  and L3 steps as their symbolic partner while using different prose.

## New Families

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Free-resolution K0 | 19K39 / 19K56 | K0 Euler class, presentation rank, and gcd of maximal minors over Z | L3, exact integer matrix minors and ranks |
| Heisenberg group | 22E60 / 22E15 | Products, inverses, and commutators in higher Heisenberg groups | L3, exact integer group operations |
| Harmonic polynomials | 31A05 / 31B05 | Harmonic conjugate, Laplacian, and boundary values | L3, Cauchy–Riemann integration and exact derivatives |
| Wirtinger/Levi forms | 32A10 / 32W50 | Wirtinger derivatives, holomorphicity, and Levi matrix | L3, exact polynomial differentiation |
| Padé approximation | 41A21 / 41A20 | Taylor coefficients and exact rational Padé approximants | L3, exact linear solve and series-order checks |
| Cyclic harmonic analysis | 43A40 / 43A70 | Cyclic convolution, autocorrelation, Plancherel energy, and character orthogonality | L3, exact integer sums |
| Closed surfaces | 57N15 / 57M20 | Euler characteristic, orientability, genus/crosscap, and classification | L3, exact CW arithmetic and classification |
| Exterior forms | 58A10 / 58A12 | Wedge products, exterior derivatives, and `d^2 = 0` | L3, exact monomial-form algebra |
| Boltzmann/Ising systems | 82B03 / 82B20 | Partition function, probabilities, mean energy, and transfer-matrix invariants | L3, exact rational arithmetic |
| Keplerian orbits | 85A04 / 85A15 | Energy, angular momentum, eccentricity, semi-major axis, apsides, and period ratios | L3, exact rational orbital mechanics |
| Layered seismic rays | 86A15 / 86A20 | Snell vertical slownesses, horizontal distance, and travel time | L3, exact rational square roots |
| Lie-group forms bridge | 22E60 + 58A10 | Maurer–Cartan vectors, left-invariant forms, pullback, bracket, and exterior derivative | L3, exact SL2 matrix arithmetic |
| Pluriharmonic bridge | 31A05 + 32A10 | Real/imaginary parts, Laplacians, and Levi forms of holomorphic polynomials in C2 | L3, direct exact binomial expansion |
| Kepler–Padé–Newton bridge | 41A21 + 65H05 + 85A04 | Padé sine/cosine, one exact Newton step for Kepler's anomaly equation | L3, exact series and Newton arithmetic |

The three bridges require every participating branch: Lie-group multiplication
and Maurer–Cartan forms for `22+58`, holomorphic real/imaginary decomposition
and Levi forms for `31+32`, and Padé approximation, Newton iteration, and
Keplerian anomaly mechanics for the three-way `41+65+85` bridge.

## Mathematical Depth by Difficulty

| Family | Depth increase |
|---|---|
| Free-resolution K0 | More free modules, larger matrices, and larger determinantal minors |
| Heisenberg group | Higher Heisenberg dimension and larger coordinates |
| Harmonic polynomials | Higher polynomial degree and more boundary points |
| Wirtinger/Levi forms | Higher total degree, more monomials, and larger evaluation points |
| Padé approximation | Higher numerator/denominator degrees, more function families, and larger scales |
| Cyclic harmonic analysis | Larger cyclic groups and larger function values |
| Closed surfaces | Larger genus/crosscap numbers and larger CW structures |
| Exterior forms | More variables, higher form degrees, more monomials, and more terms |
| Boltzmann/Ising systems | More states and larger rational weight denominators |
| Keplerian orbits | More simultaneous orbits and larger exact orbital parameters |
| Layered seismic rays | More layers and larger exact slowness/velocity parameters |
| Lie-group forms | More SL2 elementary factors and larger matrix entries |
| Pluriharmonic polynomials | Higher holomorphic degree and more complex coefficients |
| Kepler–Padé–Newton | Higher Padé degrees and larger eccentricity/anomaly ranges |

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Free-resolution K0 | `free_resolution_k0:matrix=...` |
| Heisenberg group | `heisenberg:first=...:second=...` |
| Harmonic polynomials | `harmonic_polynomial:u=...:points=...` |
| Wirtinger/Levi forms | `wirtinger_levi:terms=...:point=...` |
| Padé approximation | `pade:function=...:A=...:a=...:m=...:n=...` |
| Cyclic harmonic analysis | `cyclic_harmonic:f=...:g=...` |
| Closed surfaces | `surface_classification:V=...:E=...:F=...:orientable=...` |
| Exterior forms | `exterior_forms:alpha=...:beta=...:omega=...` |
| Boltzmann/Ising systems | `boltzmann_ising:energies=...:weights=...:T=...` |
| Keplerian orbits | `kepler:mus=...:orbits=...` |
| Layered seismic rays | `seismic_ray:p=...:layers=...` |
| Lie-group forms | `lie_group_forms:x=...:g=...:A=...:u=...:v=...` |
| Pluriharmonic polynomials | `pluriharmonic:terms=...:point=...` |
| Kepler–Padé–Newton | `kepler_pade_newton:e=...:M=...:m=...:n=...` |

## High-Capacity Structure Probes

Every family has a construction space exceeding 10,000 structures. The table
shows seeded difficulty-10 probes; the two slowest families used 2,000 draws,
and the rest used 10,000.

| Family | Distinct keys / draws |
|---|---:|
| Free-resolution K0 | 10,000 / 10,000 |
| Heisenberg group | 10,000 / 10,000 |
| Harmonic polynomials | 2,000 / 2,000 |
| Wirtinger/Levi forms | 10,000 / 10,000 |
| Padé approximation | 9,945 / 10,000 |
| Cyclic harmonic analysis | 10,000 / 10,000 |
| Closed surfaces | 9,958 / 10,000 |
| Exterior forms | 10,000 / 10,000 |
| Boltzmann/Ising systems | 10,000 / 10,000 |
| Keplerian orbits | 10,000 / 10,000 |
| Layered seismic rays | 10,000 / 10,000 |
| Lie-group forms bridge | 10,000 / 10,000 |
| Pluriharmonic bridge | 2,000 / 2,000 |
| Kepler–Padé–Newton bridge | 9,983 / 10,000 |

Repeated keys in the finite 10,000-draw samples are birthday collisions within
spaces that are still larger than 10,000 by construction.

## Post-Audit Review Fixes

- Seismic travel time now uses the physical formula
  `T_i = h_i/(v_i^2*q_i)`, including a `p=0` regression test that reduces to
  `sum_i h_i/v_i`.
- Kepler period ratios now include each orbit's gravitational parameter:
  `(T_i/T_0)^2 = (a_i/a_0)^3 * (mu_0/mu_i)`.
- Free-resolution presentation matrices are now target-by-source `m by r`
  matrices with full column rank, so they genuinely represent
  `Z^r -> Z^m`.
- Exterior-form generation enforces `deg(alpha)+deg(beta) <= n`, avoiding
  dimension-forced zero wedge products.
- The surface word framing renders "orientable" or "non-orientable" rather
  than Python booleans.
- Harmonic-polynomial and pluriharmonic generation now use direct exact
  polynomial coefficient arithmetic, and the default high-capacity test uses
  150 symbolic-family draws so the full suite stays fast.

## Validation

- Ruff: all checks pass.
- pytest: **1,371 tests pass**.
- `run_selftest` (the engine behind `mathfactory selftest`) with
  `--samples 1000`: all **28 new Batch 4 variants** and the two cosmetically
  modified inverse variants pass generated-answer, mutant-answer,
  corrupted-step, and extra-step checks (**30,000 samples**). The 12 variants
  affected by the post-audit physics/orientation fixes were rerun for another
  1,000 samples each after those fixes.
- The full pre-Batch-4 138-variant self-test remains green from Batch 3.
- The verifier package contains no `eval(...)` or `sp.sympify(...)` calls.
- The package builds successfully.
- New tests cover L2 fallback, L3 verification, every intermediate step,
  extra-step rejection, RLVR round-trips, framing/split parity, cross-branch
  codes, high-capacity structure spaces, and the 60-branch registry milestone.

## SQLite Smoke Generation

Temporary, uncommitted SQLite run with 100 attempts per framing (200 per
family) and saturation at its default settings. The 1,000-attempt saturation
window was not reached, so no saturation stops were expected or observed.

| Family | Written / attempted | Unique-structure rate | Time |
|---|---:|---:|---:|
| Free-resolution K0 | 196/200 | 0.490 | 0.713 s |
| Heisenberg group | 200/200 | 0.500 | 0.251 s |
| Harmonic polynomials | 187/200 | 0.500 | 1.737 s |
| Wirtinger/Levi forms | 196/200 | 0.500 | 0.583 s |
| Padé approximation | 200/200 | 0.500 | 0.415 s |
| Cyclic harmonic analysis | 200/200 | 0.500 | 0.293 s |
| Closed surfaces | 200/200 | 0.500 | 0.189 s |
| Exterior forms | 160/200 | 0.500 | 0.543 s |
| Boltzmann/Ising systems | 200/200 | 0.500 | 0.246 s |
| Keplerian orbits | 200/200 | 0.500 | 0.400 s |
| Layered seismic rays | 200/200 | 0.500 | 0.274 s |
| Lie-group forms bridge | 200/200 | 0.500 | 0.312 s |
| Pluriharmonic bridge | 185/200 | 0.500 | 1.002 s |
| Kepler–Padé–Newton bridge | 200/200 | 0.500 | 0.635 s |

All verification yields were 1.0, and every written row was
`L3_STEPS_SYMBOLIC`. Rejections were exact-duplicate or near-duplicate dedup
rejections. The unique-structure rate has a 0.5 maximum in this two-framing
setup because both framings share each structure.

Temporary SQLite databases, manifests, and Parquet shards were deleted after
the run. Raw metrics remain only at
`<temp>/opencode\wave2_batch4_smoke.json`, outside
the repository.

## Cosmetic Fixes

- `msc15_linear_system_inverse_v1` and
  `msc80_composite_conduction_inverse_v1` now render missing entries as JSON
  `null`, not Python `None`.

## Next Step

Pause for independent review. After review, begin the sub-branch depth batches
toward approximately 150 top computational sub-branches.