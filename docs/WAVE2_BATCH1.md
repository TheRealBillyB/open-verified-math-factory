# Wave 2 — Batch 1

**Status:** Implemented and locally committed; awaiting independent review before
Wave 2 Batch 2.

## Scope

Wave 2 Batch 1 adds 10 specialized MSC2020 top-level branches and three
cross-branch bridges, including the first three-way bridge. Every family has
two framings sharing `structure_family`, `seed_scope`, canonical
`problem_spec`, answer, and split assignment. All rows are clean L2 answer-only
rows with empty `solution_steps`.

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Plane-curve tangents | 14H50 | Tangent line at a rational point of `y**2 = x**d + a*x + b` | L2, point-on-curve and tangent equation |
| Chain-complex homology | 18G35 | Betti numbers of a finite-dimensional chain complex over Q | L2, `d**2 = 0` and exact rank-nullity |
| Legendre expansion | 33C45 | Expand `(a*x+b)**n` in the Legendre basis | L2, independent recurrence reconstruction |
| Polynomial fixed points | 37C25 | Fixed points and stability of a one-dimensional polynomial map | L2, exact root finding and derivative classification |
| Fredholm integral equation | 45B05 | Separable-kernel Fredholm equation | L2, substitution into the integral residual |
| Gram–Schmidt polynomials | 46C05 | Monic orthogonal polynomial in `L^2([a,b])` | L2, independent Gram–Schmidt reconstruction |
| Rayleigh quotient | 47A10 | Rayleigh quotient, residual norm, and eigenstate test | L2, exact matrix arithmetic |
| Euler–Lagrange extremal | 49K15 | Extremal of a quadratic action functional | L2, Euler–Lagrange residual and boundary checks |
| Boolean-circuit equivalence | 68Q05 | Circuit equivalence or counterexample | L2, Z3 equivalence plus exact counterexample evaluation |
| Normal-mode frequencies | 70J10 | Generalized normal modes of a mass-spring system | L2, exact generalized characteristic roots |
| Schur stability (bridge) | 15A18 + 37C75 | Trace, determinant, and discrete stability | L2, exact eigenvalue/root stability analysis |
| Legendre projection (bridge) | 33C45 + 46C05 | Best polynomial approximation and squared `L^2` error | L2, Legendre projection and exact error |
| Forced-oscillator action (3-way bridge) | 26A06 + 49K15 + 70J10 | Stationary trajectory and conserved energy | L2, Euler–Lagrange residual, boundaries, and energy value |

## Mathematical Depth by Difficulty

| Family | Depth increase |
|---|---|
| Plane-curve tangents | Curve degree rises from 2 to 5 |
| Chain-complex homology | More spaces/maps and larger exact rational matrices |
| Legendre expansion | Target degree rises from 2 to 6 |
| Polynomial fixed points | Linear → quadratic → cubic maps with more fixed points |
| Fredholm integral equation | More separable kernel terms and higher forcing degree |
| Gram–Schmidt polynomials | Orthogonal polynomial degree rises from 1 to 5 |
| Rayleigh quotient | Operator dimension rises from 2 to 5 |
| Euler–Lagrange extremal | Larger oscillation frequency and higher forcing degree |
| Boolean-circuit equivalence | More variables and deeper random circuits |
| Normal-mode frequencies | More degrees of freedom and denser exact matrices |
| Schur stability | Triangular → general → symmetric rational matrices |
| Legendre projection | Higher target degree and larger approximation gap |
| Forced-oscillator action | Higher oscillation frequency and wider parameter range |

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Plane-curve tangents | `plane_curve_tangent:d=...:a=...:b=...:point=...` |
| Chain-complex homology | `chain_complex:dimensions=...:maps=...` |
| Legendre expansion | `legendre_expansion:degree=...:a=...:b=...` |
| Polynomial fixed points | `polynomial_dynamics:coefficients=...:fixed_points=...` |
| Fredholm integral equation | `fredholm_separable:kernel=...:forcing=...:scale=...` |
| Gram–Schmidt polynomials | `gram_schmidt:a=...:b=...:degree=...` |
| Rayleigh quotient | `rayleigh_quotient:matrix=...:vector=...` |
| Euler–Lagrange extremal | `euler_lagrange:k=...:forcing=...:boundaries=...` |
| Boolean-circuit equivalence | `circuit_equivalence:variables=...:circuits=...` |
| Normal-mode frequencies | `normal_modes:M=...:K=...` |
| Schur stability | `schur_stability:matrix=...:scale=...` |
| Legendre projection | `legendre_projection:target=(a,b,n):degree=...` |
| Forced-oscillator action | `forced_oscillator:m=...:k=...:F=...:q=...:boundaries=...` |

## Validation

- Ruff: all checks pass.
- pytest: **769 tests pass**.
- `mathfactory selftest --samples 1000`: all **94 registered generator
  variants** pass, including generated-answer, mutant-answer, and invalid-step
  checks (**94,000 samples**).
- New tests cover spec/prose consistency, cross-framing parity, split parity,
  cross-branch MSC codes, RLVR round-trips, explicit difficulty-depth checks,
  Z3 circuit verification, and forced-oscillator energy checks.
- Wave 1 prose regressions cover expanded series numerators, self-contained
  JSON keys, signed ODE wording, and duplicate-clause-free CNF generation.

## SQLite Smoke Generation

Temporary, uncommitted SQLite run with 100 attempts per framing (200 per
family) and saturation at its default settings. The 1,000-attempt saturation
window was not reached, so no saturation stops were expected or observed.

| Family | Written / attempted | Unique-structure rate | Time |
|---|---:|---:|---:|
| Plane-curve tangents | 198/200 | 0.495 | 0.260 s |
| Chain-complex homology | 198/200 | 0.495 | 0.533 s |
| Legendre expansion | 196/200 | 0.490 | 0.671 s |
| Polynomial fixed points | 188/200 | 0.470 | 0.467 s |
| Fredholm integral equation | 193/200 | 0.495 | 0.582 s |
| Gram–Schmidt polynomials | 194/200 | 0.485 | 2.729 s |
| Rayleigh quotient | 200/200 | 0.500 | 0.211 s |
| Euler–Lagrange extremal | 198/200 | 0.495 | 1.430 s |
| Boolean-circuit equivalence | 126/200 | 0.500 | 0.630 s |
| Normal-mode frequencies | 200/200 | 0.500 | 1.700 s |
| Schur stability bridge | 200/200 | 0.500 | 0.859 s |
| Legendre projection bridge | 174/200 | 0.435 | 1.785 s |
| Forced-oscillator action bridge | 200/200 | 0.500 | 2.751 s |

All verification yields were 1.0; rejected rows were dedup rejections. The
unique-structure rate has a 0.5 maximum in this two-framing smoke setup because
both framings intentionally share each structure. Circuit equivalence had
more exact-duplicate prose collisions, but its structural unique rate remained
at the two-framing maximum.

The raw smoke JSON is at
`<temp>/opencode\wave2_batch1_smoke.json`.
It is not part of the repository.

## Wave 1 Prose Polish Included

- Rational-series prompts now render a single expanded combined numerator.
- Wave 1 word problems now explicitly state JSON keys for LP, quadratic
  constraints, and linear systems.
- The linear ODE word problem uses a signed temperature deviation and omits
  `+ (0)` when the forcing term vanishes.
- SAT generation rejects duplicate clauses up to literal order.
