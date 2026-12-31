# L3 Upgrade Batch 3 — 100% L3 Coverage

**Status:** Implemented; pending independent review.

## Milestone

This is the final L3 upgrade batch. It upgrades the remaining **21 legacy
L2-only structure families** (47 variants), adds a global 350/350 regression
test, and completes canonical L3 coverage for the entire factory:

- **350/350 registered variants (100%)** emit non-empty canonical JSON
  `solution_steps` that verify at `L3_STEPS_SYMBOLIC`.
- Every variant cleanly falls back to `L2_ANSWER_SYMBOLIC` when `steps=None`.
- Symbolic/word framings share identical steps. The five inverse and
  error-detection variants have their own genuine derivations.
- No verifier uses `eval(...)` or `sp.sympify(...)`.

## Part A — Exact Legendre Integration Speedup

`msc33_legendre_expansion` previously called generic `sp.integrate` for every
orthogonality projection. Both generator and verifier now integrate expanded
polynomials exactly with

\[
\int_{-1}^{1} x^p dx =
\begin{cases}
2/(p+1), & p \text{ even},\\
0, & p \text{ odd}.
\end{cases}
\]

Using exact SymPy rational polynomial coefficients preserves byte-identical
prompts, specs, answers, and L3 steps across the pre-speedup baseline. For 200
attempts, generation time dropped from **17.69 s to 1.293 s** (about 13.7x
faster). Both variants also passed 1,000-sample self-tests.

## Upgraded Families

| Family | Variants | Canonical derivation content |
|---|---:|---|
| Gauss–Bonnet bridge | 2 | Euler/genus/Betti data, Gauss–Bonnet area |
| Graph Gaussian curvature | 2 | local first/second derivatives, curvature formula |
| Interval topology | 2 | endpoint/segment membership, open/closed/compact classification |
| Simplicial-complex homology | 3 | sparse oriented boundaries, ranks, Betti numbers; error-flaw localization |
| Triangulated surface | 2 | Euler characteristic, genus, Betti numbers |
| Bayes posterior | 2 | prior/likelihood weights, normalization |
| Finite expectation | 2 | weighted moments and exact expectation |
| Newton iteration | 2 | Newton recurrence and exact iterates |
| Circuit equivalence | 2 | exhaustive compact truth table and counterexample |
| Normal-mode frequencies | 2 | generalized characteristic polynomial and sorted roots |
| Stress invariants | 2 | principal invariants, hydrostatic and von Mises stress |
| Channel-flow profile | 3 | momentum integration/boundaries; inverse gradient recovery |
| Vector-field divergence/curl | 2 | divergence terms, divergence, curl |
| Composite conduction | 3 | layer resistances, flux, interfaces; inverse thickness recovery |
| Quantum expectation | 2 | Hamiltonian action, moments/variance, commutator |
| Lorentz boost | 2 | Lorentz factors, boost sequence, invariant and velocity addition |
| Linear program | 2 | feasible vertices and optimal vertex |
| Zero-sum saddle | 2 | row minima/column maxima and saddle point |
| Population equilibria | 3 | equilibrium solve/Jacobian stability; inverse parameter recovery |
| Hamming(7,4) | 2 | syndrome bits, correction, data recovery |
| Linear code | 3 | syndrome, corrected codeword, parameters; error-flaw localization |

## Canonical Pilot Steps

The global canonical-JSON audit exposed six original pilot variants that had
valid L3 checks but legacy plain-text steps. They now use canonical JSON too:

- combinations: binomial formula and evaluation;
- linear systems: determinant and inverse solution;
- polynomial derivatives: function restatement and derivative.

All **180 pilot baseline cases** retain byte-identical prompts, specs, hashes,
answers, keys, and splits. The six pilot variants also passed 1,000-sample
self-tests.

## Non-Regression and Validation

- A pre-upgrade snapshot captured **1,470 cases** across the 47 target variants
  and both Legendre-expansion variants. All prompts, specs, hashes, answers,
  structure keys/families, and split assignments match exactly. Legendre L3
  steps also match byte-for-byte after the speedup.
- All 1,470 snapshot cases verify at L3 with steps and at L2 without steps;
  **0 failures**. The largest target step payload is **2,264 characters**.
- New Batch 3 tests: **559 passed**, including per-variant corruption,
  reordering, truncation, extra-step, L2-fallback, framing-parity, inverse/
  error-derivation, and the global all-350 L3/L2 regression.
- Full synchronous pytest: **4,603 tests pass**.
- `run_selftest(..., samples=1000, master_seed=42)`: all **47 target variants**
  and both Legendre variants pass generated-answer, mutant-answer,
  corrupted-step, and extra-step checks (**49,000 samples**), in addition to
  the six pilot variants (**6,000 samples**).
- Ruff formatting and lint pass, all verifier modules remain free of
  `eval`/`sympify`, and the package builds successfully.

## L3-Only SQLite Smoke Generation

A temporary, uncommitted SQLite run covered all 49 target/Legendre variants,
100 attempts per variant (**4,900 total**). Every attempt verified; **4,638
rows** were written in 20.697 seconds, all at `L3_STEPS_SYMBOLIC`. The 262
rejections were deduplication/framing-cap rejections, not verifier failures.
Temporary SQLite databases, manifests, and Parquet shards were deleted
afterward.

| Family | Written / attempted | Level | Time |
|---|---:|---|---:|
| Legendre expansion | 200/200 | L3 | 1.293 s |
| Gauss–Bonnet bridge | 178/200 | L3 | 1.004 s |
| Graph Gaussian curvature | 200/200 | L3 | 3.135 s |
| Interval topology | 200/200 | L3 | 0.201 s |
| Simplicial-complex homology | 300/300 | L3 | 2.666 s |
| Triangulated surface | 112/200 | L3 | 0.147 s |
| Bayes posterior | 200/200 | L3 | 0.199 s |
| Finite expectation | 200/200 | L3 | 0.191 s |
| Newton iteration | 190/200 | L3 | 0.193 s |
| Circuit equivalence | 136/200 | L3 | 0.958 s |
| Normal-mode frequencies | 200/200 | L3 | 4.437 s |
| Stress invariants | 196/200 | L3 | 0.310 s |
| Channel-flow profile | 300/300 | L3 | 1.113 s |
| Vector-field divergence/curl | 196/200 | L3 | 1.778 s |
| Composite conduction | 300/300 | L3 | 0.375 s |
| Quantum expectation | 200/200 | L3 | 0.355 s |
| Lorentz boost | 196/200 | L3 | 0.277 s |
| Linear program | 196/200 | L3 | 0.220 s |
| Zero-sum saddle | 200/200 | L3 | 0.203 s |
| Population equilibria | 300/300 | L3 | 0.351 s |
| Hamming(7,4) | 138/200 | L3 | 0.193 s |
| Linear code | 300/300 | L3 | 1.098 s |

Raw metrics remain outside the repository at
`<temp>/opencode\l3_upgrade_batch3_smoke.json`.

## Next Step

Pause for independent review of the 100%-L3 milestone. After review, proceed
to `render_diagram(spec)` and the Hugging Face preset packager.
