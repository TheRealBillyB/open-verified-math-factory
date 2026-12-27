# Wave 1 — Batch 1

**Status:** Implemented and locally committed; awaiting external review before Batch 2.

## Scope

Batch 1 adds six foundational families and three cross-branch bridges, and
retrofits the two remaining Phase 0 pilots to the spec-first standard.

| Family | MSC2020 | Task | Framings | Verification |
|---|---|---|---|---|
| Logic/SAT | 03 | SAT model for a CNF formula | symbolic, word problem | L2, Z3 satisfiability + candidate model check |
| Combinations | 05A | Binomial coefficient | symbolic, word problem | L3, exact factorial/evaluation steps |
| Random walk (bridge) | 05C50 + 60J10 | Stationary distribution | symbolic, word problem | L2, exact stationary equations |
| CRT | 11A07 | Simultaneous congruences | symbolic, word problem | L2, exact modular checks |
| Polynomial roots | 13A05 | Roots with multiplicity (expanded polynomial prompt) | symbolic, word problem | L2, polynomial reconstruction |
| Linear ODE | 34A30 | First-order linear ODE | symbolic, word problem | L2, ODE residual + initial condition |
| Expectation | 60A05 | Finite expectation | symbolic, word problem | L2, exact rational distribution check |
| Linear programming | 90C05 | Triangular LP | symbolic, word problem | L2, feasibility + vertex optimum |
| Linear ODE system (bridge) | 15A18 + 34A30 | Matrix ODE system | symbolic, word problem | L2, system residual + initial condition |
| Quadratic constraint (bridge) | 26B10 + 90C20 | Equality-constrained projection with explicit `L = f + lambda*(c*x + d*y - e)` convention | symbolic, word problem | L2, KKT conditions |
| Polynomial derivative (retrofit) | 26A | Polynomial derivative | symbolic, word problem | L3, derivative + step checks |

The bridges are `15 + 34`, `05 + 60`, and `26 + 90`; each carries both top-level
MSC2020 classes and is marked cross-branch by the existing schema logic.

## Spec-First Contract

Every Batch 1 family has:

- A versioned `problem_spec` with `task_type`, `inputs`, and `answer_schema`.
- A `spec_hash` and a `structure_family`.
- A `seed_scope` shared by its two framings so the same parameter instance is
  generated for both.
- A deterministic renderer. The verifier uses only `problem_spec`, not prose.
- A `verify_spec()` implementation and RLVR support through
  `verify_answer(..., steps=...)`.

The two legacy Phase 0 prose parsers remain available for old rows. New rows use
the spec path and fail closed if a verifier does not support their spec.

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Logic/SAT | `logic_sat:n=...:clauses=<canonical clause list>` |
| Combinations | `combinations:n=...:k=...` |
| Random walk | `random_walk_stationary:n=...:edges=<sorted edge list>` |
| CRT | `crt:moduli=<sorted moduli>` (residue classes are translation-equivalent) |
| Polynomial roots | `polynomial_roots:degree=...:roots=<sorted roots>` |
| Linear ODE | `linear_ode:a=...:b=...:y0=...` |
| Expectation | `probability_expectation:pairs=<GCD-normalized sorted (value, weight) pairs>` |
| Linear program | `lp_triangle:<GCD-normalized a,b,c and p,q>` |
| Linear ODE system | `la_ode_system:A=<canonical matrix>:x0=...` |
| Quadratic constraint | `quadratic_constraint:a=...:b=...:<GCD-normalized c,d,e>` |
| Polynomial derivative | `polynomial_derivative:<canonical expression>` |

These projections intentionally avoid graph-isomorphism or semantic-equivalence
claims beyond what is encoded. Reviewers should check that no two mathematically
different instances collapse to the same key.

## Verification Levels

New Batch 1 families use clean L2 answer-only rows with empty
`solution_steps`, except where noted below. They reject non-empty steps rather
than claiming unverified L3.

- Combinations and polynomial derivative retain L3 exact step checking.
- Linear systems retain L3 determinant/solution-step checking.
- The Z3 verifier checks formula satisfiability and the candidate assignment
  independently of the planted construction.

## Validation

- Ruff: all checks pass.
- pytest: **217 tests pass**.
- `mathfactory selftest --samples 1000`: all 22 registered generator variants
  pass, including generated-answer, mutant-answer, and invalid-step checks.
- Wave 1 tests cover spec/prose consistency, cross-framing spec/structure/split
  parity, cross-branch MSC codes, mutant answers, malformed steps, and RLVR
  round-trips with and without steps.

## SQLite Smoke Generation

A temporary, uncommitted SQLite run used 100 attempts per framing (200 per
family), `--task-batch-size 100`, and saturation disabled to measure full yield.

| Family | Written / attempted | Unique-structure rate | Time |
|---|---:|---:|---:|
| Logic/SAT | 200/200 | 0.500 | 0.706 s |
| Random walk bridge | 128/200 | 0.320 | 0.150 s |
| Combinations | 106/200 | 0.265 | 0.086 s |
| CRT | 194/200 | 0.485 | 0.131 s |
| Polynomial roots | 198/200 | 0.495 | 0.451 s |
| Linear ODE system bridge | 200/200 | 0.500 | 5.595 s |
| Polynomial derivative | 164/200 | 0.410 | 0.450 s |
| Quadratic constraint bridge | 200/200 | 0.500 | 0.149 s |
| Linear ODE | 188/200 | 0.470 | 0.229 s |
| Expectation | 200/200 | 0.500 | 0.128 s |
| Linear programming | 198/200 | 0.495 | 0.133 s |

The raw smoke JSON is at
`<temp>/opencode\wave1_batch1_smoke.json`.
It is not part of the repository.

## Notes for Review

- The linear ODE system bridge is the expensive family (~0.028 s/attempt in the
  smoke run) because exact matrix-exponential expressions are checked by ODE
  residual and initial condition. Difficulties 1–7 now use unimodular
  integer-eigenvalue matrices; difficulties 8–10 retain symmetric irrational-eigenvalue
  cases. It is correct but should still be optimized before very large runs.
- Low unique-structure rates for combinations/random walks reflect genuine
  finite parameter spaces and duplicate rejection, not verifier failures.
- All smoke verification yields were 1.0; rejected rows were dedup rejections.
