# L3 Upgrade Batch 1

**Status:** Implemented; pending independent review.

## Scope

This is the first of three L3 upgrade passes. It upgrades **21 older
L2-only structure families** (43 variants) to independently derived,
verifier-checked canonical JSON solution steps. L3 coverage rises from 218 to
**261 of 350 registered variants**; 89 variants remain for Batches 2 and 3.

## Depth Batch 6 Polish

- **40C05 Cesàro summability:** periods now have zero sum, so partial sums are
  genuinely periodic and their Cesàro means converge. `cesaro_limit` is the
  exact mean of one partial-sum period, not the mean of the original sequence.
  The verifier rejects nonzero-sum periods. Grandi's alternating series
  `(1,-1)` now correctly has limit `1/2`, and the regression checks that the
  even-index errors decrease toward zero.
- **28D05 measure-preserving maps:** `orbit_steps` is now at least
  `max(2, difficulty // 2)`, so Birkhoff averages always traverse a
  multi-step orbit.
- **65N06 finite differences:** word prompts use the grammatical article
  (`a 5 by 5 lattice`, while retaining `an` for vowel-sound numbers such as
  8 and 11).

The six affected variants passed 1,000-sample self-tests.

## L3 Contract

- Existing `problem_spec`, `spec_hash`, structure keys, final answers,
  prompts, split assignments, and framing semantics are unchanged.
- Valid canonical JSON steps return `L3_STEPS_SYMBOLIC`.
- `steps=None` or an empty step tuple returns `L2_ANSWER_SYMBOLIC`.
- Corrupted intermediate values, missing steps, reordered steps, and extra
  unverified steps all fail.
- Symbolic/word framings share identical steps. Inverse and error-detection
  framings emit their own genuine derivations: target-solution substitution
  and recovery for inverse linear systems, and corrupted-step localization
  plus corrected recomputation for error-detection variants.
- Step payloads remain compact; the largest total step payload in the
  1,290-case regression snapshot was 2,524 characters.
- No `eval(...)` or `sp.sympify(...)` was introduced.

## Upgraded Families

| Family | Variants | Canonical derivation content |
|---|---:|---|
| Logic SAT | 2 | satisfying witness, literal values, clause checks |
| Random-walk stationary distribution | 2 | degrees, total degree, stationary distribution |
| Combinatorial counting | 3 | inclusion–exclusion/derangement terms plus error-detection steps |
| Divisibility lattice | 2 | common divisors/multiples, join and meet |
| Finite magma properties | 2 | operation-table property witnesses |
| Chinese remainder theorem | 2 | partial products, inverses, reconstruction |
| Finite-field inverse | 2 | extended-Euclid rounds, Bézout identity, reduction |
| Polynomial roots | 2 | factorization/multiplicity and substitution checks |
| Plane-curve tangent | 2 | gradient/slope and tangent-line evaluation |
| Linear ODE systems | 2 | matrix exponential and closed-form solution |
| Matrix Schur stability | 2 | scaled matrix, trace/determinant, classification |
| Channel heat coefficients | 2 | velocity/temperature coefficients and boundaries |
| Quantum measurement | 2 | spectral data, probabilities, expectation |
| Controllability | 2 | controllability matrix, Gramian determinant/rank |
| Linear-system inverse | 1 | target substitution and missing-entry recovery |
| Polynomial-ring division | 3 | quotient/remainder plus error-detection steps |
| Ring idempotents | 2 | squarefree factorization and multiplication checks |
| Lie brackets | 2 | structure constants, commutator, trace form |
| Chain-complex homology | 2 | boundary matrices, ranks, Betti numbers |
| Permutation order | 2 | cycles, cycle lengths, least common multiple |
| Fourier linear combinations | 2 | moments/contributions and coefficient extraction |

## Non-Regression and Validation

- A pre-upgrade snapshot captured **1,290 cases** across the 43 target
  variants. After the upgrade, every prompt, `problem_spec`, `spec_hash`,
  structure key, final answer, and structure family matched exactly.
- All 1,290 snapshot cases verify at L3 with their generated steps and at L2
  with `steps=None`; **0 failures**.
- Dedicated L3 upgrade tests: **192 passed**, covering corruption of every
  intermediate step, reordering, truncation, extra steps, and framing parity.
- Full synchronous pytest: **3,804 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **43 upgraded
  variants** and the six Part A variants pass generated-answer,
  mutant-answer, corrupted-step, and extra-step checks (**49,000 samples**).
- Ruff formatting and lint pass; the package builds successfully.

## L3-Only SQLite Smoke Generation

A temporary, uncommitted SQLite run covered all 43 upgraded variants, 100
attempts per variant (**4,300 total**). Every attempt verified; **3,930
rows** were written, all at `L3_STEPS_SYMBOLIC`. Rejections were dedup
rejections, not verifier failures. Temporary SQLite databases, manifests,
and Parquet shards were deleted afterward.

| Family | Written / attempted | Level | Time |
|---|---:|---|---:|
| Logic SAT | 200/200 | L3 | 0.694 s |
| Random-walk stationary distribution | 132/200 | L3 | 0.166 s |
| Combinatorial counting | 300/300 | L3 | 0.208 s |
| Divisibility lattice | 194/200 | L3 | 0.140 s |
| Finite magma properties | 140/200 | L3 | 0.193 s |
| Chinese remainder theorem | 190/200 | L3 | 0.156 s |
| Finite-field inverse | 138/200 | L3 | 0.157 s |
| Polynomial roots | 192/200 | L3 | 1.939 s |
| Plane-curve tangent | 198/200 | L3 | 0.164 s |
| Linear ODE systems | 198/200 | L3 | 13.561 s |
| Matrix Schur stability | 196/200 | L3 | 0.770 s |
| Channel heat coefficients | 200/200 | L3 | 2.067 s |
| Quantum measurement | 192/200 | L3 | 0.365 s |
| Controllability | 200/200 | L3 | 0.329 s |
| Linear-system inverse | 98/100 | L3 | 0.166 s |
| Polynomial-ring division | 300/300 | L3 | 0.303 s |
| Ring idempotents | 134/200 | L3 | 0.216 s |
| Lie brackets | 200/200 | L3 | 0.344 s |
| Chain-complex homology | 200/200 | L3 | 0.536 s |
| Permutation order | 136/200 | L3 | 0.112 s |
| Fourier linear combinations | 192/200 | L3 | 4.454 s |

Raw metrics remain outside the repository at
`<temp>/opencode\l3_upgrade_batch1_smoke.json`.

## Next Step

Pause for independent review of L3 Upgrade Batch 1 before starting Batch 2.
