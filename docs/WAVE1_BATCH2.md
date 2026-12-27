# Wave 1 — Batch 2

**Status:** Implemented, audited, and locally committed; Batch 3 is now pending external review.

## Scope

Batch 2 adds six foundational families and three cross-branch bridges. All new
families use the same spec-first contract, two deterministic framings, shared
`structure_family`/`seed_scope`, and clean L2 answer-only rows with empty
`solution_steps`.

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Divisibility lattice | 06A06 | Join and meet in a divisor lattice whose prime factors and exponents grow with difficulty | L2, exact lattice enumeration and gcd/lcm cross-check |
| Permutation order | 20B30 | Order of a permutation | L2, independent permutation iteration |
| Heat equation | 35K05 | Heat-mode solution on an interval, with 2–3 mode superpositions at higher difficulties | L2, PDE residual and boundary/initial checks |
| Triangle area | 51M04 | Twice the area of a triangle | L2, exact cross product |
| Zero-sum saddle | 91A05 | Pure saddle point of a 2x2 game | L2, maximin/minimax checks |
| Hamming(7,4) | 94B05 | Decode a one-bit error | L2, syndrome and parity checks |
| Controllability (bridge) | 15A18 + 93B05 | Rank of the controllability matrix | L2, exact rank computation |
| Bayesian posterior (bridge) | 60A05 + 62F15 | Posterior from prior and relative likelihood | L2, exact Bayes rule |
| Fourier coefficients (bridge) | 26A42 + 42A16 | Fourier coefficients of polynomial/trigonometric functions | L2, exact Fourier moment formulas |

The bridge families are `15 + 93`, `60 + 62`, and `26 + 42`; each carries both
top-level MSC2020 classes.

Post-audit hardening makes every word framing state its answer schema and
mathematical convention. Bayesian prompts render the actual hypothesis count;
the Fourier bridge uses `26A42` (not fractional calculus `26A33`) and exact
constant expressions; Hamming prompts specify even parity, parity/data
positions, and JSON keys.

## Structural Projections

| Family | `structure_key` projection |
|---|---|
| Divisibility lattice | `divisibility_lattice:n=...:pair=<sorted a,b>`; `n` gains prime factors/exponents with difficulty |
| Permutation order | `permutation_order:n=...:permutation=...` |
| Heat equation | `heat_mode:terms=<(mode, amplitude), ...>:c=...`; mode count grows 1 → 2 → 3 |
| Triangle area | `triangle_double_area:points=<sorted vertices>` |
| Zero-sum saddle | `zero_sum_saddle:matrix=<row-major matrix>` |
| Hamming(7,4) | `hamming74:received=<7-bit word>` |
| Controllability | `controllability:A=<canonical matrix>:B=...` |
| Bayesian posterior | `bayes_posterior:prior=<GCD-normalized>:likelihood=<GCD-normalized>` |
| Fourier coefficients | `fourier_series:function=<canonical>:terms=...`; polynomial degree and trig terms grow with difficulty |

## Validation

- Ruff: all checks pass.
- pytest: **347 tests pass**.
- `mathfactory selftest --samples 1000`: all 42 registered generator variants
  pass, including generated-answer, mutant-answer, and invalid-step checks.
- Batch 2 tests cover spec/prose consistency, cross-framing spec/structure/split
  parity, cross-branch MSC codes, mutant answers, malformed steps, and RLVR
  round-trips.

## SQLite Smoke Generation

Temporary, uncommitted SQLite run with 100 attempts per framing (200 per
family), `--task-batch-size 100`, and saturation disabled to measure full yield.

| Family | Written / attempted | Unique-structure rate | Time |
|---|---:|---:|---:|
| Divisibility lattice | 192/200 | 0.480 | 0.242 s |
| Permutation order | 134/200 | 0.335 | 0.106 s |
| Heat equation | 180/200 | 0.450 | 1.143 s |
| Triangle area | 200/200 | 0.500 | 0.119 s |
| Zero-sum saddle | 200/200 | 0.500 | 0.187 s |
| Hamming(7,4) | 144/200 | 0.360 | 0.138 s |
| Controllability bridge | 198/200 | 0.495 | 0.239 s |
| Bayesian posterior bridge | 200/200 | 0.500 | 0.130 s |
| Fourier bridge | 180/200 | 0.450 | 2.006 s |

The raw smoke JSON is at
`<temp>/opencode\wave1_batch2_smoke.json`.
It is not part of the repository.

## Notes for Review

- All smoke verification yields were 1.0; rejected rows were dedup rejections.
- The Fourier bridge now uses exact Fourier moment formulas rather than generic
  symbolic integration, reducing the smoke run to about 0.010 s/attempt while
  retaining direct-integral regression checks in the test suite.
- Heat-equation and Hamming families have smaller finite parameter spaces, so
  duplicate/framing-cap rejections are expected at this sample size.
