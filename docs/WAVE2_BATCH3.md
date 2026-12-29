# Wave 2 — Batch 3

**Status:** Implemented and reviewed; Wave 2 Batch 4 completes the 60/60
main-branch milestone and builds L3-first steps for all new families.

## Scope

Wave 2 Batch 3 adds the final broad-coverage Mathematical Biology branch, four
high-capacity sibling families for early-saturating Wave 1 branches, and the
first inverse and error-detection framings. The collection now has **65
structure families and 138 registered variants**, covering 49 primary MSC2020
top-level branches.

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Population equilibria | 92D25 / 92D30 | Non-negative equilibria and Jacobian stability for logistic harvesting, Lotka–Volterra, and SIR models | L2, exact equilibrium equations and stability criteria |
| Combinatorial counting | 05A05 / 05A10 | Multinomial coefficients, restricted derangements, and inclusion–exclusion counts | L2, exact integer formulas |
| Polynomial-ring division | 16A05 / 16A08 | Quotient, remainder, and monic GCD in `F_p[x]` | L2, exact Euclidean division and GCD |
| Simplicial homology | 55U10 | Boundary matrices, Euler characteristic, and rational Betti numbers of finite simplicial complexes | L2, exact boundary construction and rational ranks |
| Binary linear block codes | 94A15 / 94B05 | Syndrome decoding, minimum distance, and exact code rate from a parity-check matrix | L2, exhaustive GF(2) nullspace and nearest-codeword checks |
| Inverse framings (15, 76, 80, 92) | — | Recover a hidden matrix/RHS entry, pressure gradient, layer thickness, or population parameter | L2, unique inverse parameter reconstruction |
| Error-detection framings (05, 16, 55, 94) | — | Locate the sole flawed step in a derivation and supply its corrected value | L2, independent recomputation of every derivation step |

The four inverse and four error-detection variants share their base family's
`structure_family`, `seed_scope`, and `structure_key`. The eight affected
families therefore have three distinct framings per structure, within the
3–5 framing cap. All new Batch 3 rows are L2 answer-only rows with empty
`solution_steps`; the linear-system smoke group also includes its pre-existing
L3 symbolic and word-problem framings.

## Mathematical Depth by Difficulty

| Family | Depth increase |
|---|---|
| Population equilibria | Logistic harvesting (one-dimensional) → Lotka–Volterra (two-dimensional) → SIR (three-dimensional with endemic threshold) |
| Combinatorial counting | Multinomial coefficients → restricted derangements on larger forbidden-position sets → inclusion–exclusion over as many as six primes |
| Polynomial-ring division | Higher dividend/divisor degrees and larger finite fields; small primes receive degree boosts to avoid a small-instance ceiling |
| Simplicial homology | Five to ten vertices, more edges/triangles, larger boundary matrices, and higher possible Betti numbers |
| Binary linear block codes | Block length, information length, and redundancy grow; higher levels use distinct nonunit information columns in the systematic parity-check matrix, giving minimum distance at least 3 and nontrivial single-error syndrome decoding |
| Inverse framings | Inherit the base family's depth while hiding one uniquely recoverable parameter |
| Error-detection framings | More complex derivations and a deterministically generated single flaw among multiple typed values |

The 92 family deliberately uses different model classes by difficulty band:
logistic harvesting at levels 1–3, Lotka–Volterra at 4–6, and SIR at 7–10.
The SIR model uses

`dS/dt = mu*(N-S) - beta*S*I`,
`dI/dt = beta*S*I - (gamma+mu)*I`,
`dR/dt = gamma*I - mu*R`.

Generated SIR parameters satisfy `beta*N > gamma+mu`, so the disease-free
equilibrium is unstable and the endemic equilibrium is stable. Equilibrium
points are sorted lexicographically and exact rational coordinates are used.

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Population equilibria | `population_equilibria:model=...:inputs=...` |
| Combinatorial counting | `multinomial:total=...:parts=...`, `derangement:n=...:forbidden=...`, or `inclusion_exclusion:N=...:primes=...` |
| Polynomial-ring division | `polynomial_ring_division:p=...:A=...:B=...` |
| Simplicial homology | `simplicial_complex:V=...:edges=...:triangles=...` |
| Binary linear block codes | `linear_code:n=...:k=...:H=...:received=...` |
| Inverse framings | The corresponding base-family `structure_key`, unchanged |
| Error-detection framings | The corresponding base-family `structure_key`, unchanged |

## High-Capacity Structure Probes

At difficulty 10, each new sibling family has a construction space exceeding
10,000 structures. Ten thousand seeded draws per family produced the following
numbers of distinct `structure_key` values:

| Family | Distinct keys / 10,000 draws |
|---|---:|
| Population equilibria | 9,998 |
| Combinatorial counting | 9,989 |
| Polynomial-ring division | 10,000 |
| Simplicial homology | 10,000 |
| Binary linear block codes | 10,000 |

The small number of repeated keys in a finite 10,000-draw sample is expected
birthday collision behavior, not a cap in the underlying parameter space.

## New Framing Contracts

### Inverse framings

| Base family | Hidden parameter | Answer schema |
|---|---|---|
| Linear systems (15) | One matrix entry (or RHS entry in the zero-solution fallback) | `{"value": integer}` |
| Channel flow (76) | Pressure-gradient parameter `G` | `{"gradient": integer}` |
| Composite conduction (80) | One positive layer thickness | `{"thickness": positive integer}` |
| Population equilibria (92) | Logistic harvest, Lotka–Volterra `gamma`, or SIR `gamma` | `{"harvest": integer}` or `{"gamma": integer}` |

Each inverse problem includes the target output and every other parameter
needed to make the missing value unique. Verifiers reconstruct the target and
check uniqueness rather than trusting generator metadata.

### Error-detection framings

| Base family | Derivation steps checked | Correction type |
|---|---|---|
| Combinatorial counting (05) | Three formula/evaluation steps | Exact integer |
| Polynomial-ring division (16) | Quotient, remainder, monic GCD | Ascending coefficient list |
| Simplicial homology (55) | `boundary_1`, `boundary_2`, Euler characteristic, Betti numbers | Matrix, integer, or Betti list |
| Binary linear codes (94) | Syndrome, decoded codeword, minimum distance, rate | Bit list, integer, or exact rational string |

The problem text numbers steps from 0. The answer is
`{"flawed_step": index, "corrected_value": value}`. Verifiers independently
recompute all steps, require exactly one mismatch in `problem_spec`, and check
both the reported index and correction.

## Batch 2 Review Fixes and Audit Robustness Included

- Quantum-measurement bases now use columns as eigenvectors, matching
  `H*B = B*Lambda`. Regression tests explicitly check
  `H*col_i(B) = lambda_i*col_i(B)` and
  `p_i = (col_i(B)·psi)^2 / ||psi||^2`.
- Lorentz-boost prompts list only the velocities actually applied and use
  singular/plural wording correctly.
- Vector-field prompts render `P(x,y,z) = ...`, `Q = ...`, `R = ...` instead
  of raw monomial-triple JSON.
- Channel-flow prompts omit zero-slope terms rather than printing `+ (0)*y`.
- Linear-recurrence prompts render `u(t)` rather than `u(t+0)`.

- The error-detection linear-code prompt now states the unique
  Hamming-nearest-codeword decoding rule and syndrome definition.
- Population-stability verification accepts mathematically equivalent generic
  labels (`unstable`/`neutral`) alongside the more specific
  `unstable saddle`/`neutral center` labels.
- The inclusion-exclusion verifier now rejects non-prime or out-of-range prime
  inputs instead of assuming pairwise coprimality.

## Validation

- Ruff: all checks pass.
- pytest: **1,097 tests pass**.
- `mathfactory selftest --samples 1000`: all **138 registered generator
  variants** pass generated-answer, mutant-answer, and invalid-step checks
  (**138,000 samples**).
- The verifier package contains no `eval(...)` or `sp.sympify(...)` calls.
- New tests cover framing parity, split parity, inverse uniqueness,
  error-detection localization/correction, RLVR round-trips, quantum column
  eigenvectors and Born probabilities, prose regressions, and high-capacity
  structure spaces.

## SQLite Smoke Generation

Temporary, uncommitted SQLite run with 100 attempts per framing. Each row below
combines the base symbolic framing, word-problem framing, and the new inverse
or error-detection framing: 300 attempts per family. The 1,000-attempt
saturation window was not reached, so no saturation stops were expected or
observed.

| Family / framing group | Written / attempted | Unique-structure rate | Time |
|---|---:|---:|---:|
| Population equilibria + inverse | 300/300 | 0.333 | 0.413 s |
| Combinatorial counting + error detection | 300/300 | 0.333 | 0.189 s |
| Polynomial-ring division + error detection | 300/300 | 0.333 | 0.271 s |
| Simplicial homology + error detection | 297/300 | 0.330 | 1.423 s |
| Binary linear code + error detection | 300/300 | 0.333 | 0.782 s |
| Linear system + inverse | 297/300 | 0.330 | 0.483 s |
| Channel flow + inverse | 297/300 | 0.330 | 0.600 s |
| Composite conduction + inverse | 300/300 | 0.333 | 0.263 s |

All verification yields were 1.0. The three reduced-yield rows were caused only
by exact-duplicate or already-used-framing dedup rejections. With three
framings per shared structure, the unique-structure rate has a 1/3 maximum.

Temporary SQLite databases, manifests, and Parquet shards were deleted after
the run. Raw metrics remain only at
`<temp>/opencode\wave2_batch3_smoke.json`, outside
the repository.