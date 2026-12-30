# Depth Batch 5

**Status:** Implemented; pending independent review.

## Scope

Depth Batch 5 adds **15 L3-first structure families**, **30 registered
variants**, and 15 new three-character MSC2020 prefixes, bringing the collection
to **156 structure families, 320 registered variants, and 135 three-character
sub-branches**.

Every family has symbolic and word-problem framings sharing
`structure_family`, `seed_scope`, canonical `problem_spec`, `spec_hash`,
structure key, answer, and solution steps. Prompts state the required JSON
keys and conventions without raw construction dictionaries,
unformatted placeholders, or construction-mode spoilers.

## Depth Batch 4 Prompt Fixes

- The M/M/1 concentration word prompt now interpolates the exact deviation
  value `k` instead of printing the literal `{deviation}`.
- Normed-space prompts render matrices as standard row-major nested lists
  such as `[[-2,5],[-6,6],[7,2]]` rather than malformed `pmatrix` rows.
- Complex-power-series prompts explicitly require `[real, imag]` pairs of
  exact rational strings, use singular/plural coefficient wording correctly,
  and denote Cauchy-product coefficients by `d_k = sum_{i+j=k} c_i b_j`.
- A global regression scans every registered variant and fails on
  multi-character unformatted `{identifier}` placeholders. The six affected
  Batch 4 variants all passed 1,000-sample self-tests.

## L3-First Contract

- Every row has non-empty canonical JSON `solution_steps`.
- Correct steps return `L3_STEPS_SYMBOLIC`; `steps=None` returns
  `L2_ANSWER_SYMBOLIC`.
- Corrupting any step, deleting/reordering steps, or appending an unverified
  step fails.
- Stored rows and RLVR round-trips preserve the L3 contract.
- Verifier modules contain no `eval(...)` or `sp.sympify(...)`.

## New Families

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Automata and formal languages | 03D05 | DFA traces, acceptance, reachability, Myhill–Nerode minimization | independent execution and partition refinement |
| Heyting and distributive algebras | 06D20 | Relative pseudo-complements, negation, excluded middle | order-derived meet/join and exhaustive candidate maxima |
| Modular forms and Hecke relations | 11F11 | Eisenstein coefficients, multiplicativity, prime-power checks | exact divisor sums and Hecke identities |
| Continued fractions | 11J70 | Simple continued fractions, convergents, determinant identities | Euclidean expansion and exact recurrence checks |
| Monomial ideals | 14M25 | Dickson reduction and Hilbert functions | minimal divisibility antichain and inclusion–exclusion |
| Finite categories and pullbacks | 18A30 | Composition, mono/epi/iso classes, universal objects, pullbacks | function composition and fiber-product enumeration |
| Linear groups over finite fields | 20G40 | Group orders, determinant, inverse, multiplicative order | modular Gauss–Jordan and group-order exponent reduction |
| Analytic inequalities | 26D15 | Weighted means, Cauchy–Schwarz deficit, Jensen gap | exact weighted finite sums |
| Lyapunov stability | 34D20 | Continuous-time Lyapunov equations and positive-definiteness | independent exact linear solve and Sylvester checks |
| First-order transport PDEs | 35F10 | Method-of-characteristics polynomial solutions and residuals | exact characteristic integration and substitution |
| One-dimensional discrete maps | 37E05 | Orbits, periodic detection, orbit multipliers | exact rational iteration and cycle products |
| Reflection groups and isometries | 51F15 | Rational reflections/rotations, composition, fixed spaces | exact orthogonal matrices, determinants, nullspaces |
| Queueing theory | 60K25 | M/M/1 and M/M/1/K distributions, blocking, L, W, Little's law | exact normalized distributions and metric identities |
| Finite-difference heat schemes | 65M06 | Diffusion number, CFL check, FTCS grid evolution | exact rational recurrence and Dirichlet checks |
| Combinatorial algorithms | 68W40 | 0/1 knapsack and Huffman prefix codes | exact dynamic programming and canonical merge checks |

## High-Capacity Structure Probes

Seeded difficulty-10 probes used the symbolic variant. Duplicate keys in
finite samples are birthday collisions or lower-dimensional strata, not a
construction ceiling. Follow-up 30,000-draw probes confirmed more than 10,000
distinct canonical keys for every family that fell below that mark in the
10,000-draw table.

| Family | Distinct keys / 10,000 draws | Distinct keys / 30,000 draws |
|---|---:|---:|
| Automata and formal languages | 9,650 | 25,752 |
| Heyting and distributive algebras | 10,000 | — |
| Modular forms and Hecke relations | 10,000 | — |
| Continued fractions | 8,993 | 21,751 |
| Monomial ideals | 10,000 | — |
| Finite categories and pullbacks | 10,000 | — |
| Linear groups over finite fields | 10,000 | — |
| Analytic inequalities | 10,000 | — |
| Lyapunov stability | 9,905 | 29,194 |
| First-order transport PDEs | 10,000 | — |
| One-dimensional discrete maps | 5,499 | 13,897 |
| Reflection groups and isometries | 10,000 | — |
| Queueing theory | 7,606 | 18,157 |
| Finite-difference heat schemes | 10,000 | — |
| Combinatorial algorithms | 10,000 | — |

The default pytest capacity probes use 150 symbolic-family draws. Larger
probes stay outside the default suite. Interval-map generation varies orbit
length and uses widened bounded parameter/initial-value grids; its 30,000-draw
probe confirms the construction space exceeds 10,000 without exceeding exact
value limits.

## Validation

- Ruff formatting and lint: all checks pass.
- Full synchronous pytest: **3,087 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **30 new variants**
  and the six modified Batch 4 prompt-fix variants pass generated-answer,
  mutant-answer, corrupted-step, and extra-step checks (**36,000 samples**).
- New tests cover framing/spec/answer/step parity, split assignment, L2
  fallback, L3 verification, every intermediate step, extra-step rejection,
  RLVR round-trips, all 15 new MSC codes, high-capacity structures, registry
  counts, anti-spoiler prompts, global placeholder detection, and hand-solved
  mathematical regressions for every new family.
- The package builds successfully.

## SQLite Smoke Generation

A temporary, uncommitted SQLite run attempted 100 rows per framing (200 per
family, 3,000 total). Every attempt verified; **2,835 rows** were written, all
at `L3_STEPS_SYMBOLIC`. Rejections were exact- or near-duplicate dedup
rejections, not verifier failures. The saturation window was not reached.

| Family | Written / attempted | Unique-structure rate | Rejections | Time |
|---|---:|---:|---|---:|
| Automata and formal languages | 200/200 | 0.500 | none | 0.536 s |
| Heyting and distributive algebras | 136/200 | 0.500 | 64 near-duplicate | 1.017 s |
| Modular forms and Hecke relations | 185/200 | 0.500 | 15 near-duplicate | 0.390 s |
| Continued fractions | 200/200 | 0.500 | none | 0.294 s |
| Monomial ideals | 195/200 | 0.500 | 5 near-duplicate | 0.428 s |
| Finite categories and pullbacks | 127/200 | 0.475 | 6 exact, 67 near-duplicate | 1.002 s |
| Linear groups over finite fields | 200/200 | 0.500 | none | 0.311 s |
| Analytic inequalities | 200/200 | 0.500 | none | 0.288 s |
| Lyapunov stability | 200/200 | 0.500 | none | 0.290 s |
| First-order transport PDEs | 200/200 | 0.500 | none | 0.423 s |
| One-dimensional discrete maps | 192/200 | 0.480 | 8 exact duplicate | 0.252 s |
| Reflection groups and isometries | 200/200 | 0.500 | none | 0.400 s |
| Queueing theory | 200/200 | 0.500 | none | 0.297 s |
| Finite-difference heat schemes | 200/200 | 0.500 | none | 0.475 s |
| Combinatorial algorithms | 200/200 | 0.500 | none | 0.292 s |

Temporary SQLite databases, manifests, and Parquet shards were deleted after
the run. Raw metrics remain outside the repository at
`<temp>/opencode\depth_batch5_smoke.json`.

## Next Step

Pause for independent review of Depth Batch 5 and the prompt fixes. Continue
with Depth Batch 6 after review; that milestone is planned to reach 150
three-character sub-branches.
