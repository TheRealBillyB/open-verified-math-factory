# Wave 2 — Batch 2

**Status:** Implemented and reviewed; the independent-audit follow-up fixes are
included in Wave 2 Batch 3. See [WAVE2_BATCH3.md](WAVE2_BATCH3.md) for the
quantum-column, prompt-polish, and new-framing details.

## Scope

Wave 2 Batch 2 expands the collection to 60 structure families and 120
registered framings, covering approximately 50 MSC2020 top-level branches. It
adds 10 specialized mathematical-physics/algebra branches and three
cross-branch bridges, including a three-way fluid/heat bridge.

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Finite magma properties | 08A05 | Associativity and identity of a finite operation table | L2, exhaustive table enumeration |
| Lie bracket/trace form | 17B05 | Matrix commutator and trace form | L2, exact matrix products |
| Linear recurrence closed form | 39A10 | Closed-form solution of a linear recurrence | L2, initial terms and recurrence residual |
| Laplace transform | 44A10 | Exact transform of polynomial/exponential/trigonometric signals | L2, independent transform reconstruction |
| Stress invariants | 74A10 | Principal invariants, hydrostatic and von Mises stress | L2, exact tensor invariants |
| Channel-flow profile | 76D05 | Exact Couette–Poiseuille profile with optional linear body force | L2, momentum residual and boundaries |
| Vector-field div/curl | 78A25 | Divergence and curl of a polynomial vector field | L2, independent partial derivatives |
| Composite conduction | 80A20 | Heat flux and interface temperatures in a layered slab | L2, exact thermal-resistance checks |
| Quantum expectation | 81P15 | Norm, expectation, variance, and commutator | L2, exact finite-dimensional operator arithmetic |
| Lorentz boosts | 83A05 | Rational boosts, invariant interval, and velocity addition | L2, exact Lorentz transformations |
| Quantum measurement (bridge) | 15A18 + 81P15 | Eigenbasis, measurement probabilities, and expectation | L2, orthonormal eigenbasis checks and Born rule |
| Laplace ODE (bridge) | 34A30 + 44A10 | Solve a forced ODE and return both `Y(s)` and `y(t)` | L2, time-domain ODE and Laplace-domain identity |
| Channel heat coefficients (3-way bridge) | 15A06 + 76D05 + 80A20 | Poiseuille velocity and viscous-dissipation temperature coefficients | L2, exact polynomial coefficient equations and boundaries |

## Mathematical Depth by Difficulty

| Family | Depth increase |
|---|---|
| Finite magma properties | More elements and larger operation tables |
| Lie bracket/trace form | `sl_2` → `sl_3` → `sl_4` matrix size |
| Linear recurrence closed form | First-order → second-order → third-order recurrences |
| Laplace transform | Polynomial → exponential-polynomial → damped trigonometric signals |
| Stress invariants | 2D plane stress → full 3D tensor invariants |
| Channel-flow profile | Couette/Poiseuille → moving-wall flow → linear body-force cubic profiles |
| Vector-field div/curl | Higher polynomial degree and more terms per component |
| Composite conduction | More thermal-resistance layers and interfaces |
| Quantum expectation | Larger finite-dimensional operator matrices |
| Lorentz boosts | One → two → three successive rational boosts |
| Quantum measurement | Larger Hilbert spaces and rational orthogonal eigenbases |
| Laplace ODE | Higher-degree exponential-polynomial forcing |
| Channel heat coefficients | Quadratic/quartic low-order profiles → cubic/sextic profiles with linear body force |

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Finite magma properties | `finite_magma:n=...:table=...` |
| Lie bracket/trace form | `lie_bracket:A=...:B=...` |
| Linear recurrence closed form | `linear_recurrence:order=...:recurrence=...:initial=...` |
| Laplace transform | `laplace_transform:kind=...:coefficients=...:a=...:b=...` |
| Stress invariants | `stress_invariants:tensor=...` |
| Channel-flow profile | `channel_flow:G=...:G1=...:mu=...:H=...:U=...` |
| Vector-field div/curl | `vector_field_div_curl:components=...` |
| Composite conduction | `composite_conduction:layers=...:temperatures=...` |
| Quantum expectation | `quantum_expectation:H=...:A=...:psi=...` |
| Lorentz boosts | `lorentz_boost:beta=...:velocity=...:event=...:count=...` |
| Quantum measurement | `quantum_measurement:H=...:basis=...:psi=...` |
| Laplace ODE | `laplace_ode:a=...:b=...:forcing=...:y0=...` |
| Channel heat coefficients | `channel_heat:H=...:mu=...:k=...:G=...:G1=...:U=...:T=...` |

## Validation

- Ruff: all checks pass.
- pytest: **985 tests pass**.
- `mathfactory selftest --samples 1000`: all **120 registered generator
  variants** pass, including generated-answer, mutant-answer, and invalid-step
  checks (**120,000 samples**).
- New tests cover spec/prose consistency, cross-framing parity, split parity,
  cross-branch MSC codes, RLVR round-trips, explicit difficulty-depth checks,
  exact circuit rewrites without double-NOT shortcuts, and the absence of
  `sp.sympify(...)` in verifier source.
- The safe parser now permits a constant integer base raised to one allowed
  symbolic exponent (for example `2**t`) while continuing to reject `x**t`.

## SQLite Smoke Generation

Temporary, uncommitted SQLite run with 100 attempts per framing (200 per
family) and saturation at its default settings. The 1,000-attempt saturation
window was not reached, so no saturation stops were expected or observed.

| Family | Written / attempted | Unique-structure rate | Time |
|---|---:|---:|---:|
| Finite magma properties | 169/200 | 0.425 | 0.350 s |
| Lie bracket/trace form | 200/200 | 0.500 | 0.188 s |
| Linear recurrence closed form | 180/200 | 0.450 | 0.890 s |
| Laplace transform | 160/200 | 0.400 | 4.481 s |
| Stress invariants | 198/200 | 0.495 | 0.210 s |
| Channel-flow profile | 198/200 | 0.495 | 0.493 s |
| Vector-field div/curl | 188/200 | 0.500 | 1.042 s |
| Composite conduction | 200/200 | 0.500 | 0.178 s |
| Quantum expectation | 200/200 | 0.500 | 0.267 s |
| Lorentz boosts | 200/200 | 0.500 | 0.207 s |
| Quantum measurement bridge | 187/200 | 0.500 | 0.337 s |
| Laplace ODE bridge | 200/200 | 0.500 | 4.977 s |
| Channel heat coefficients bridge | 200/200 | 0.500 | 1.972 s |

All verification yields were 1.0; rejected rows were dedup rejections. The
unique-structure rate has a 0.5 maximum in this two-framing setup because both
framings intentionally share each structure.

The raw smoke JSON is at
`<temp>/opencode\wave2_batch2_smoke.json`.
It is not part of the repository.

## Batch 1 Review Fixes Included

- Equivalent Boolean circuits now use algebraic rewrites (De Morgan, XOR
  expansion, commutativity, and output-gate substitution) instead of a
  double-NOT append shortcut.
- The polynomial-roots verifier no longer calls `sp.sympify(...)`.
- Schur-stability matrices render as plain exact entries rather than
  `(1)/(1)`.
- Forced-oscillator prompts substitute numeric `m`, `k`, and `F` into the
  energy formula.
- Polynomial/kernel prose no longer emits redundant `*x**0` or `*t**0`
  factors.
