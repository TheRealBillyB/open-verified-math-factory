# Wave 1 — Batch 3

**Status:** Implemented and locally committed; awaiting external review before
any further wave or batch.

## Scope

Batch 3 completes the remaining Wave 1 MSC2020 groups named in the roadmap:
10 foundational families and three cross-branch bridges. Every family has two
framings sharing `structure_family`, `seed_scope`, canonical `problem_spec`,
answer, and split assignment. New rows are clean L2 answer-only rows with empty
`solution_steps`.

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Finite-field inverse | 12E20 | Inverse in `GF(p^d)` via an irreducible polynomial modulus | L2, irreducibility plus independent modular multiplication |
| Ring idempotents | 16A10 | All idempotents of `Z/nZ` for squarefree `n` | L2, independent CRT decomposition |
| Interval union measure | 28A12 | Lebesgue measure of a finite union of closed intervals | L2, exact sweep-line merging |
| Complex residue | 30C30 | Residue of a polynomial times an exponential at a pole | L2, independent Laurent expansion |
| Rational series sum | 40A30 | Sum an infinite rational series | L2, exact harmonic/telescoping identity |
| Convex hull area | 52A10 + 52C05 | Twice the area of a lattice-point convex hull | L2, independent monotonic-chain hull and shoelace formula |
| Gaussian curvature | 53A05 | Gaussian curvature of a polynomial graph at a point | L2, first/second fundamental forms |
| Interval topology | 54A10 + 54D30 | Open, closed, and compact classifications in `R` | L2, endpoint membership plus Heine–Borel |
| Triangulated surface | 55M25 | Euler characteristic, genus, and rational Betti numbers | L2, triangulation identities and surface classification |
| Newton iteration | 65H10 | Exact rational Newton iterates for `x^k-a` | L2, independent exact recurrence |
| Step-density probability (bridge) | 28A25 + 60A05 | Event probability under a normalized step density | L2, exact density normalization and event measure |
| Residue trig integral (bridge) | 30C30 + 42A16 | `integral_0^(2*pi) (a+b*cos(theta))^-n d theta` | L2, unit-circle residue construction and independent parameter differentiation |
| Gauss–Bonnet (bridge) | 53A05 + 55M25 | Surface topology from curvature integral and mesh | L2, Gauss–Bonnet plus Euler/genus/Betti checks |

The three bridge families are `28 + 60`, `30 + 42`, and `53 + 55`; each carries
both top-level MSC2020 classes.

## Mathematical Depth by Difficulty

| Family | Depth increase |
|---|---|
| Finite-field inverse | Larger characteristic and extension degree (up to `GF(7**4)`), not just larger elements |
| Ring idempotents | More prime/CRT components (up to six), producing up to 64 idempotents |
| Interval union measure | More intervals with overlap/touching configurations |
| Complex residue | Higher pole order and numerator degree |
| Rational series sum | More shifted partial-fraction components |
| Convex hull area | More candidate points and more interior/hull configurations |
| Gaussian curvature | Higher total polynomial degree (up to five) |
| Interval topology | More intervals and mixed open/closed endpoint patterns |
| Triangulated surface | Higher genus and larger triangulations |
| Newton iteration | Higher polynomial degree and more exact iterations |
| Step-density probability | More density bins and more event components |
| Residue trig integral | Higher denominator pole order and wider denominator families |
| Gauss–Bonnet | Higher genus with consistent curvature/area data |

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Finite-field inverse | `finite_field_inverse:p=...:modulus=...:element=...` |
| Ring idempotents | `ring_idempotents:n=...:primes=...` |
| Interval union measure | `interval_union_measure:intervals=<sorted endpoints>` |
| Complex residue | `complex_residue:center=...:order=...:rate=...:numerator=...` |
| Rational series sum | `rational_series_sum:weights=...` |
| Convex hull area | `convex_hull_double_area:points=<sorted distinct points>` |
| Gaussian curvature | `graph_gaussian_curvature:f=<expression>:point=...` |
| Interval topology | `interval_topology:intervals=<endpoints and closure flags>` |
| Triangulated surface | `triangulated_surface:V=...:E=...:F=...` |
| Newton iteration | `newton_iteration:power=...:radicand=...:initial=...:iterations=...` |
| Step-density probability | `step_density_probability:breakpoints=...:weights=<GCD-normalized>:events=...` |
| Residue trig integral | `residue_trig_integral:a=...:b=...:n=...` |
| Gauss–Bonnet | `gauss_bonnet:V=...:E=...:F=...:K=...:area=...` |

## Validation

- Ruff: all checks pass.
- pytest: **553 tests pass**.
- `mathfactory selftest --samples 1000`: all **68 registered generator
  variants** pass, including generated-answer, mutant-answer, and invalid-step
  checks. The parameter-space expansions were followed by targeted 1,000-sample
  reruns of every affected family.
- Batch 3 tests cover spec/prose consistency, cross-framing spec/structure/split
  parity, cross-branch MSC codes, RLVR round-trips, mutant answers, malformed
  steps, and explicit difficulty-depth assertions.
- Independent reference checks compare complex residues against direct Laurent
  series and residue trigonometric integrals against direct symbolic
  integration.

## SQLite Smoke Generation

Temporary, uncommitted SQLite run with 100 attempts per framing (200 per
family), `--task-batch-size 100`, and saturation disabled to measure full yield.

| Family | Written / attempted | Unique-structure rate | Time |
|---|---:|---:|---:|
| Finite-field inverse | 130/200 | 0.325 | 0.250 s |
| Ring idempotents | 134/200 | 0.335 | 0.136 s |
| Interval union measure | 196/200 | 0.490 | 0.124 s |
| Complex residue | 200/200 | 0.500 | 4.179 s |
| Rational series sum | 126/200 | 0.405 | 0.546 s |
| Convex hull area | 200/200 | 0.500 | 0.136 s |
| Gaussian curvature | 200/200 | 0.500 | 1.073 s |
| Interval topology | 200/200 | 0.500 | 0.170 s |
| Triangulated surface | 98/200 | 0.245 | 0.107 s |
| Newton iteration | 170/200 | 0.425 | 0.115 s |
| Step-density probability bridge | 200/200 | 0.500 | 0.190 s |
| Residue trig integral bridge | 132/200 | 0.330 | 2.820 s |
| Gauss–Bonnet bridge | 144/200 | 0.360 | 0.333 s |

The raw smoke JSON is at
`<temp>/opencode\wave1_batch3_smoke.json`.
It is not part of the repository.

## Notes for Review

- All smoke verification yields were 1.0; rejected rows were dedup rejections.
- Finite-field, ring, series, topology, and triangulation families have finite
  parameter spaces at low difficulty, so duplicate/framing-cap rejections are
  expected at this sample size. Their higher-difficulty branches add algebraic
  degree, CRT components, term count, genus, or geometric complexity.
- Complex-residue generation is the slowest new family (~0.021 s/attempt),
  followed by the residue-integral bridge (~0.014 s/attempt); both use exact
  symbolic methods and remain within a practical range for batch generation.
