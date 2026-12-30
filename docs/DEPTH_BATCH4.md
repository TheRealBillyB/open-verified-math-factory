# Depth Batch 4

**Status:** Implemented; pending independent review.

## Scope

Depth Batch 4 adds **15 L3-first structure families**, **30 registered
variants**, and 15 new three-character MSC2020 prefixes, bringing the collection
to **141 structure families, 290 registered variants, and 120 three-character
sub-branches**.

Every family has symbolic and word-problem framings sharing
`structure_family`, `seed_scope`, canonical `problem_spec`, `spec_hash`,
structure key, answer, and solution steps. Prompts state the required JSON
keys and conventions without embedding raw construction dictionaries or
revealing construction-mode labels.

## Depth Batch 3 Anti-Spoiler and Prose Polish

- Finite-lattice prompts no longer identify the order as N5, M3, Boolean, or a
  chain; the complete order-pair list is the only construction input.
- Planar-ODE prompts no longer print the construction mode. At difficulty 3
  and above, node Jacobians are non-diagonal determinant-one conjugates of
  diagonal or Jordan rate matrices, with nonzero off-diagonal entries.
- Conic–conic prompts retain only the general definitions of `bezout_degree`,
  `sum_affine_multiplicities`, and `remaining_degree`; they no longer reveal
  the instance's affine count or remaining degree.
- Lattice-polytope and Riemannian-metric prompts now describe rectangles,
  triangles, hulls, polynomial metrics, and evaluation points in mathematical
  prose instead of embedded raw JSON.

Regression tests cover all five prompt fixes and coupled node generation. All
ten modified Batch 3 variants passed 1,000-sample self-tests.

## L3-First Contract

- Every row has non-empty canonical JSON `solution_steps`.
- Correct steps return `L3_STEPS_SYMBOLIC`; `steps=None` returns
  `L2_ANSWER_SYMBOLIC`.
- Corrupting any step, deleting/reordering steps, or appending an unverified
  step fails.
- Stored rows and RLVR round-trips preserve the L3 contract.
- Verifier modules contain no `eval(...)` or `sp.sympify(...)`.
- Exact JSON comparison supports legitimate `null` answers such as a missing
  inverse, Condorcet winner, or DC gain.

## New Families

| Family | MSC2020 | Task | Verification |
|---|---|---|---|
| Finite relations and functions | 03E20 | Relation closures, equivalence partitions, function classification | independent closure and fiber calculations |
| Partition hooks and tableaux | 05E10 | Conjugates, hook lengths, SYT counts, power sums | arm/leg hooks, factorial formula, direct powers |
| Binary quadratic forms | 11E12 | Discriminants, Gauss reduction, unimodular transforms | independent reduction and Gram-transform checks |
| Quadratic integer rings | 11R11 | Integral bases, discriminants, norms, units, prime splitting | basis arithmetic and Legendre/discriminant rules |
| Gaussian integers | 13F05 | Euclidean division, gcd, norms, associates | exact complex division and Euclidean remainder bounds |
| Group algebras | 16S34 | Cyclic convolution, augmentation, trace, idempotents, inverses | exact circulant solve and convolution checks |
| Free group words | 20F05 | Free/cyclic reduction, inverses, conjugacy, abelianization | stack reduction and rotation checks |
| Complex power series | 30B10 | Radius, partial sums, Cauchy products | exact complex rational arithmetic |
| Gamma and beta functions | 33B15 | Gamma, half-integer Gamma, Beta, Pochhammer values | factorial identities and direct products |
| Normed spaces | 46B20 | Vector/operator norms, dual pairings, Hölder margin | exact absolute-sum and row/column maxima |
| Concentration bounds | 60F10 | Moments, tails, Markov/Chebyshev bounds and slack | exact normalized finite sums |
| Bayesian decision theory | 62C10 | Quadratic/absolute/0–1 posteriors, expected losses, Bayes action/risk | normalized likelihood weights and exact losses |
| String algorithms | 68R15 | Levenshtein distance/alignment, KMP prefix function, period | dynamic programming and prefix-function checks |
| Voting theory | 91B12 | Pairwise margins, Borda, Copeland, Condorcet winner | pairwise ballot comparisons |
| Discrete-time control | 93C55 | Transfer function, Markov parameters, DC gain | independent characteristic/resolvent series checks |

## High-Capacity Structure Probes

Seeded difficulty-10 probes used the symbolic variant. Duplicate keys in
finite samples are birthday collisions or lower-dimensional strata, not a
construction ceiling. Follow-up 30,000-draw probes confirmed more than 10,000
distinct canonical keys for every family that fell below that mark in the
10,000-draw table.

| Family | Distinct keys / 10,000 draws | Distinct keys / 30,000 draws |
|---|---:|---:|
| Finite relations and functions | 9,994 | 29,922 |
| Partition hooks and tableaux | 10,000 | — |
| Binary quadratic forms | 8,246 | 18,057 |
| Quadratic integer rings | 9,848 | 28,667 |
| Gaussian integers | 9,679 | 27,929 |
| Group algebras | 9,996 | 29,953 |
| Free group words | 9,576 | 28,108 |
| Complex power series | 10,000 | — |
| Gamma and beta functions | 9,803 | 28,372 |
| Normed spaces | 9,999 | 30,000 |
| Concentration bounds | 10,000 | — |
| Bayesian decision theory | 10,000 | — |
| String algorithms | 10,000 | — |
| Voting theory | 9,999 | 29,992 |
| Discrete-time control | 10,000 | — |

The default pytest capacity probes use 150 symbolic-family draws. Larger
probes stay outside the default suite.

## Validation

- Ruff formatting and lint: all checks pass.
- Full synchronous pytest: **2,705 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **30 new variants**
  and the ten modified Batch 3 prompt-fix variants pass generated-answer,
  mutant-answer, corrupted-step, and extra-step checks (**40,000 samples**).
- New tests cover framing/spec/answer/step parity, split assignment, L2
  fallback, L3 verification, every intermediate step, extra-step rejection,
  RLVR round-trips, all 15 new MSC codes, high-capacity structures, registry
  counts, anti-spoiler prompts, and 15 hand-solved mathematical regressions.
- A 2,700-prompt prose scan found no raw JSON construction dictionaries or
  construction-mode labels.
- The package builds successfully.

## SQLite Smoke Generation

A temporary, uncommitted SQLite run attempted 100 rows per framing (200 per
family, 3,000 total). Every attempt verified; **2,865 rows** were written, all
at `L3_STEPS_SYMBOLIC`. Rejections were exact- or near-duplicate dedup
rejections, not verifier failures. The saturation window was not reached.

| Family | Written / attempted | Unique-structure rate | Rejections | Time |
|---|---:|---:|---|---:|
| Finite relations and functions | 176/200 | 0.500 | 24 near-duplicate | 0.580 s |
| Partition hooks and tableaux | 198/200 | 0.500 | 2 near-duplicate | 0.307 s |
| Binary quadratic forms | 172/200 | 0.500 | 28 near-duplicate | 0.345 s |
| Quadratic integer rings | 198/200 | 0.500 | 2 near-duplicate | 0.290 s |
| Gaussian integers | 147/200 | 0.500 | 53 near-duplicate | 0.358 s |
| Group algebras | 200/200 | 0.500 | none | 0.446 s |
| Free group words | 194/200 | 0.500 | 6 near-duplicate | 0.291 s |
| Complex power series | 200/200 | 0.500 | none | 0.292 s |
| Gamma and beta functions | 198/200 | 0.495 | 2 exact duplicate | 0.207 s |
| Normed spaces | 200/200 | 0.500 | none | 0.239 s |
| Concentration bounds | 200/200 | 0.500 | none | 0.346 s |
| Bayesian decision theory | 197/200 | 0.500 | 3 near-duplicate | 0.412 s |
| String algorithms | 199/200 | 0.500 | 1 near-duplicate | 0.374 s |
| Voting theory | 196/200 | 0.500 | 4 near-duplicate | 0.336 s |
| Discrete-time control | 190/200 | 0.495 | 2 exact, 8 near-duplicate | 0.399 s |

Temporary SQLite databases, manifests, and Parquet shards were deleted after
the run. Raw metrics remain outside the repository at
`<temp>/opencode\depth_batch4_smoke.json`.

## Next Step

Pause for independent review of Depth Batch 4 and the prompt fixes. Continue
with further L3-first sub-branch depth batches after review.
