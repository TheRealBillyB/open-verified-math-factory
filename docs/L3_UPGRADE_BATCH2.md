# L3 Upgrade Batch 2

**Status:** Implemented; pending independent review.

## Scope

This is the second of three L3 upgrade passes. It upgrades **21 older
L2-only structure families** (42 variants) to independently derived,
verifier-checked canonical JSON solution steps. L3 coverage rises from 261 to
**303 of 350 registered variants**; 47 variants remain for Batch 3.

## L3 Contract

- Existing `problem_spec`, `spec_hash`, structure keys, final answers,
  prompts, split assignments, and framing semantics are unchanged.
- Valid canonical JSON steps return `L3_STEPS_SYMBOLIC`.
- `steps=None` or an empty step tuple returns `L2_ANSWER_SYMBOLIC`.
- Corrupted intermediate values, missing steps, reordered steps, and extra
  unverified steps all fail.
- Symbolic and word framings share identical steps.
- Step payloads remain compact; the largest total step payload in the
  1,260-case regression snapshot was 921 characters.
- No `eval(...)` or `sp.sympify(...)` was introduced.

## Upgraded Families

| Family | Variants | Canonical derivation content |
|---|---:|---|
| Forced-oscillator action | 2 | Euler–Lagrange solution, stationary trajectory, conserved energy |
| Quadratic constraint | 2 | feasibility, Lagrange stationarity, objective value |
| Step-density probability | 2 | density normalization, event overlap masses, exact probability |
| Interval-union measure | 2 | interval merging, component lengths, measure sum |
| Residue trigonometric integral | 2 | unit-circle substitution, pole data, residue extraction, value |
| Complex residues | 2 | pole terms and residue |
| Legendre projection | 2 | projection coefficients and squared residual |
| Legendre expansion | 2 | Legendre recurrence and orthogonality |
| Laplace-transform ODE | 2 | transfer function, initial conditions, time-domain solution |
| Linear ODE | 2 | integrating factor and characteristic solution |
| Heat modes | 2 | modal eigenvalues/eigenfunctions, decay terms, superposition |
| Polynomial fixed points | 2 | polynomial derivative, fixed points, stability classification |
| Linear recurrence closed form | 2 | characteristic roots, initial conditions, closed form |
| Rational series sum | 2 | partial fractions and telescoping harmonic sum |
| Laplace transform | 2 | integral rules, frequency shifting, derivative rule, linearity |
| Separable Fredholm equation | 2 | forcing moments, separable moment system, solution reconstruction |
| Gram–Schmidt polynomials | 2 | projections, norms, monic orthogonal polynomial |
| Rayleigh quotient | 2 | operator action, quotient, variational and eigenvector checks |
| Euler–Lagrange extremal | 2 | Euler–Lagrange derivative, ansatz, extremal solution |
| Triangle area | 2 | edge vectors, cross product, twice-area |
| Convex-hull area | 2 | hull vertices and shoelace area |

## Non-Regression and Validation

- A pre-upgrade snapshot captured **1,260 cases** across the 42 target
  variants. After the upgrade, every prompt, `problem_spec`, `spec_hash`,
  structure key, final answer, structure family, and split assignment matched
  exactly.
- All 1,260 snapshot cases verify at L3 with generated steps and at L2 with
  `steps=None`; **0 failures**.
- Dedicated L3 upgrade tests: **240 passed** (189 family contract/framing-parity
  cases plus 51 focused track tests), covering corruption, reordering,
  truncation, extra steps, and framing parity.
- Full synchronous pytest: **4,044 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **42 upgraded
  variants** pass generated-answer, mutant-answer, corrupted-step, and
  extra-step checks (**42,000 samples**, 693.36 seconds total).
- Ruff formatting and lint pass, all verifier modules remain free of
  `eval`/`sympify`, and the package builds successfully.

## L3-Only SQLite Smoke Generation

A temporary, uncommitted SQLite run covered all 42 upgraded variants, 100
attempts per variant (**4,200 total**). Every attempt verified; **3,905 rows**
were written in 54.585 seconds, all at `L3_STEPS_SYMBOLIC`. The 295 rejections
were deduplication/framing-cap rejections, not verifier failures. Temporary
SQLite databases, manifests, and Parquet shards were deleted afterward.

| Family | Written / attempted | Level | Time |
|---|---:|---|---:|
| Forced-oscillator action | 198/200 | L3 | 3.334 s |
| Quadratic constraint | 200/200 | L3 | 0.174 s |
| Step-density probability | 200/200 | L3 | 0.221 s |
| Interval-union measure | 196/200 | L3 | 0.128 s |
| Residue trigonometric integral | 116/200 | L3 | 3.287 s |
| Complex residues | 192/200 | L3 | 3.952 s |
| Legendre projection | 180/200 | L3 | 1.935 s |
| Legendre expansion | 200/200 | L3 | 17.692 s |
| Laplace-transform ODE | 200/200 | L3 | 5.964 s |
| Linear ODE | 192/200 | L3 | 0.302 s |
| Heat modes | 174/200 | L3 | 1.262 s |
| Polynomial fixed points | 180/200 | L3 | 0.497 s |
| Linear recurrence closed form | 184/200 | L3 | 1.187 s |
| Rational series sum | 160/200 | L3 | 0.496 s |
| Laplace transform | 142/200 | L3 | 5.243 s |
| Separable Fredholm equation | 195/200 | L3 | 0.720 s |
| Gram–Schmidt polynomials | 196/200 | L3 | 3.699 s |
| Rayleigh quotient | 200/200 | L3 | 0.239 s |
| Euler–Lagrange extremal | 200/200 | L3 | 3.976 s |
| Triangle area | 200/200 | L3 | 0.132 s |
| Convex-hull area | 200/200 | L3 | 0.147 s |

Raw metrics remain outside the repository at
`<temp>/opencode\l3_upgrade_batch2_smoke.json`.

## Next Step

Pause for independent review of L3 Upgrade Batch 2 before starting the final
L3 Upgrade Batch 3 (303 to 350 of 350 variants).
