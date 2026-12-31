# Implementation Roadmap

This project uses a **breadth-first, iterative wave strategy**: build a rock-solid core engine first, ship a balanced multi-branch v1 early to verify quality and get community feedback, then expand breadth across all MSC2020 sub-branches and deepen each branch until measurable diminishing returns.

---

## Phase 0: Core Factory Harness (Build First)
**Goal:** Build and test the reusable infrastructure before writing dozens of branch generators.

**Status:** Completed and hardened on 2026-12-27. See
[PHASE0_STATUS.md](PHASE0_STATUS.md) for verification results and the 1M-row
SQLite dedup benchmark.

- [x] Repository skeleton (`src/mathfactory/`): CLI runner, worker pool (scaled for 24 CPU cores), deterministic seeding, structured logging.
- [x] `ProblemGenerator` & `Verifier` plugin registry + automated self-test runner. `mathfactory generate` runs a 1,000-case preflight per generator by default (`--skip-selftest` is available for development).
- [x] Verification harness supporting `L2_ANSWER_SYMBOLIC` (SymPy, exact arithmetic, and Z3) and `L3_STEPS_SYMBOLIC` (step-by-step equivalence checking).
- [x] Three-layer deduplication & anti-leakage engine (exact hash, near-dup SimHash, canonical AST `structure_hash` with configurable 3–5 framing cap, and `train`/`test` isolation).
- [x] Saturation & quality dashboard script (reports yield rate, `unique_structure_rate`, difficulty histogram, and verification-level distribution per branch).
- [x] ZSTD Parquet exporter matching the schema in `ARCHITECTURE.md`, plus standalone `verify_answer()` RLVR package.
- [x] Pilot with 2–3 contrasting generators (e.g., Linear Algebra, Combinatorics, Calculus) to validate the end-to-end pipeline.

### Pre-Wave 1 Hardening (Completed)
- [x] Non-commutative-safe structural canonicalization.
- [x] Spec-first verification contract proven on linear systems with symbolic and word-problem framings.
- [x] Shared structure-family/seed-scope handling so framings share splits and caps.
- [x] Canonical JSON `problem_spec` + `spec_hash` Parquet columns and receipt binding.
- [x] RLVR spec-hash validation.
- [x] SQLite persistent dedup backend with two-phase shard recovery and same-run resume.
- [x] 1M-candidate backend equivalence/performance benchmark with row-order and recovery checks.

---

## Wave 1: Foundational Breadth (Target v1 Release: ~500k–1M Rows)
**Goal:** Cover the most widely used core mathematical branches with **temporary soft caps** (e.g., 2k–10k per branch depending on depth) so breadth comes first, plus an initial cross-branch bridge suite.

### Batch 1 (Implemented)
See [WAVE1_BATCH1.md](WAVE1_BATCH1.md) for the 6 foundational families, 3 bridges,
2 retrofitted pilots, spec schemas, verification levels, and smoke results.

### Batch 2 (Implemented)
See [WAVE1_BATCH2.md](WAVE1_BATCH2.md) for the next 6 foundational families, 3
bridges, verification levels, and smoke results.

### Batch 3 (Implemented; Wave 1 Complete)
See [WAVE1_BATCH3.md](WAVE1_BATCH3.md) for the remaining 10 foundational
families, 3 bridges, difficulty-depth design, verification levels, and smoke
results.

### Priority Core MSC2020 Groups
1. **Foundations & Discrete:** Logic & Set Theory (`03`), Combinatorics & Graph Theory (`05`), Order & Lattices (`06`), Elementary & Algebraic Number Theory (`11`).
2. **Algebra:** Linear & Multilinear Algebra / Matrix Theory (`15`), Commutative Algebra & Polynomials (`13`), Group Theory (`20`), Field Theory & Finite Fields (`12`), Ring Theory (`16`).
3. **Analysis & Calculus:** Real Functions / Single & Multivariable Calculus (`26`), Complex Variables (`30`), Sequences & Series (`40`), Ordinary Differential Equations (`34`), Partial Differential Equations (`35`), Fourier / Harmonic Analysis (`42`), Measure & Integration (`28`).
4. **Geometry & Topology:** Geometry (`51`), Convex & Discrete Geometry (`52`), Differential Geometry (`53`), General & Algebraic Topology (`54`, `55`).
5. **Applied & Computational:** Probability Theory & Stochastic Processes (`60`), Statistics (`62`), Numerical Analysis (`65`), Operations Research & Optimization (`90`), Game Theory & Economics Math (`91`), Information / Coding Theory (`94`), Systems & Control (`93`).

### Wave 1 Deliverables
- [ ] Initial generators + independent verifiers across the core groups above.
- [ ] First **Cross-Branch Bridge** pack (10–20 multi-domain generators pairing major branches).
- [ ] Publish **v1.0** on Hugging Face (`balanced_core` + per-branch configs + held-out `test` split + RLVR verifier package).
- [ ] Optional low-cost validation: small 1.5B–3B QLoRA fine-tune sanity check (~a few dollars on RunPod) to confirm real downstream benchmark gains.

### Generator & Verifier Quality Standards (Applies to All Waves)
- **Anti-template-ceiling:** Higher `difficulty` levels must increase genuine mathematical depth (algebraic degree, superposition modes, CRT/extension components, pole order, multi-step composition)—never ignore `difficulty` or restrict a family to a tiny ~100-instance template.
- **Self-contained prompts & RLVR clarity:** Every framing (including word problems) must explicitly state its exact JSON schema/keys, indexing (`0`- vs `1`-based), ordering, and mathematical conventions (e.g., Lagrangian sign, Fourier `a0` vs `a0/2`, even/odd parity).
- **No answer spoilers or bridge shortcuts:** Never print un-scrambled answers in prompts (e.g., unexpanded factored polynomials), and ensure cross-branch bridge problems genuinely require *both* branches rather than giving redundant inputs that bypass one branch.
- **Zero `eval`-based parsing:** Verifiers must use the safe AST-whitelisted parser (`parse_sympy_expression`) and exact/symbolic helpers—never `eval` or `sp.sympify(str)` on strings.

---

## Wave 2: Full MSC2020 Coverage & Depth Passes (Target: Multi-Million → 10M+ Rows)
**Goal:** Expand across the long tail of specialized MSC2020 branches and sub-branches, lift temporary soft caps, and raise the mathematical ceiling by deepening every major branch until automatic saturation triggers.

- [x] **Broad MSC2020 coverage:** Target **~50–55** of the 60 problem-solving top-level MSC2020 classes (excluding meta classes `00`, `01`, `97`), expanding into specialized areas such as Category Theory (`18`), Algebraic Geometry (`14`), Functional Analysis (`46`), Operator Theory (`47`), Calculus of Variations (`49`), Dynamical Systems & Ergodic Theory (`37`), Special Functions (`33`), Integral Equations (`45`), and Mathematical Physics. Wave 2 Batch 4 completes all **60 / 60** mathematical top-level branches; see [WAVE2_BATCH4.md](WAVE2_BATCH4.md).
- [ ] **Multi-family depth (solving diminishing returns):** Grow each major branch from 1 initial family to **5–10+ distinct problem families** (targeting **150–250+ families** total), so volume comes from real mathematical breadth rather than repeating one template. Depth Batch 1 begins this pass with 15 additional computational families across `11`, `15`, `26`, `60`, and `62`; the collection then had **94 structure families and 196 variants**. Depth Batch 2 adds 16 more families across `05B/05C`, `11B/11N`, `13P`, `15B`, `20D`, `26C`, `34B`, `35L`, `51N`, `60G`, `62E`, `65D`, `65F`, and `90B`, bringing the collection to **111 structure families and 230 variants**. Depth Batch 3 adds 15 more families across `03C`, `06B`, `11C`, `11G`, `12F`, `14Q`, `20C`, `30C`, `34C`, `35J`, `42C`, `52B`, `53C`, `62H`, and `65L`, bringing the collection to **126 structure families, 260 variants, and 105 three-character sub-branches**. Depth Batch 4 adds 15 more families across `03E`, `05E`, `11E`, `11R`, `13F`, `16S`, `20F`, `30B`, `33B`, `46B`, `60F`, `62C`, `68R`, `91B`, and `93C`, bringing the collection to **141 structure families, 290 variants, and 120 three-character sub-branches**. Depth Batch 5 adds 15 more families across `03D`, `06D`, `11F`, `11J`, `14M`, `18A`, `20G`, `26D`, `34D`, `35F`, `37E`, `51F`, `60K`, `65M`, and `68W`, bringing the collection to **156 structure families, 320 variants, and 135 three-character sub-branches**. Depth Batch 6 adds 15 more families across `11Y`, `13B`, `16D`, `20E`, `26E`, `28D`, `34K`, `40C`, `42B`, `47B`, `51A`, `54E`, `65N`, `70H`, and `81Q`, reaching the milestone of **171 structure families, 350 variants, and 150 three-character sub-branches**.
- [x] **Richer task framings per structure:** Add `inverse` ("given the output, recover the missing parameter/constraint") and `error_detection` ("identify the invalid step in a flawed derivation") alongside `symbolic` and `word_problem` (within the 3–5 per-structure framing cap). First four inverse and four error-detection framings are implemented in [WAVE2_BATCH3.md](WAVE2_BATCH3.md).
- [ ] **Formal proofs:** Add `L4_FORMAL_PROOF` (Lean 4) generators/checkers for proof-centric and abstract branches where symbolic CAS alone isn't enough (abstract algebra, real analysis, topology, logic, category/operator theory).
- [ ] **Cross-Branch Bridges:** Scale to **30–50+ cross-branch bridge families**, including 3-way compositions across algebra, analysis, geometry/topology, probability, and discrete math.
- [ ] **Saturation-guided depth passes:** Run generation passes per branch using SQLite novelty tracking, stopping each generator automatically once its novelty yield flattens.

### Wave 2 Batch 1 (Implemented; Reviewed)
See [WAVE2_BATCH1.md](WAVE2_BATCH1.md) for the first 10 specialized MSC2020
top-level families, 3 cross-branch bridges (including the first 3-way bridge),
depth design, verification, and SQLite smoke results.

### Wave 2 Batch 2 (Implemented; Reviewed)
See [WAVE2_BATCH2.md](WAVE2_BATCH2.md) for the next 10 specialized
mathematical-physics/algebra branches, 3 bridges, review fixes, and SQLite
smoke results.

### Wave 2 Batch 3 (Implemented; Reviewed)
See [WAVE2_BATCH3.md](WAVE2_BATCH3.md) for Mathematical Biology (`92`), the
four high-capacity `05`/`16`/`55`/`94` sibling families, four inverse framings,
four error-detection framings, Batch 2 review fixes, and SQLite smoke results.

### Wave 2 Batch 4 (Implemented; Pending External Review)
See [WAVE2_BATCH4.md](WAVE2_BATCH4.md) for the final 11 mathematical MSC2020
top-level branches, three bridges (including the `41+65+85` three-way bridge),
L3-first verified solution steps, and SQLite smoke results.

### Depth Batch 1 (Implemented with Post-Audit Corrections; Pending Review)
See [DEPTH_BATCH1.md](DEPTH_BATCH1.md) for the first 15 L3-first computational
sub-branch families across `11`, `15`, `26`, `60`, and `62`, including exact
Diophantine/Pell methods, matrix decompositions, multivariable integration,
discrete distributions, and OLS regression. The collection at that milestone
had 94 structure families and 196 registered variants.

### Depth Batch 2 (Implemented; Pending Independent Review)
See [DEPTH_BATCH2.md](DEPTH_BATCH2.md) for 16 L3-first families covering designs,
graph spanning trees, modular sequences, multiplicative functions, resultants,
special matrices, finite groups, Sturm roots, BVP/Green functions, wave
solutions, circle geometry, gambler's ruin, order statistics/contingency,
quadrature, iterative linear algebra, and network flows. An additional `05D`
Turan-graph family compensates for the pre-existing `05C50` bridge, so the
milestone reaches 90 three-character sub-branches. The collection now has 111
structure families and 230 registered variants.

### Depth Batch 3 (Implemented; Pending Independent Review)
See [DEPTH_BATCH3.md](DEPTH_BATCH3.md) for 15 L3-first families covering finite
model theory, finite lattices, Smith normal form, elliptic curves, algebraic
field extensions, curve intersections, character theory, Möbius maps, planar
ODEs, elliptic PDEs, Haar wavelets, lattice polytopes, Riemannian metrics,
multivariate statistics, and numerical ODE solvers. The collection now has 126
structure families, 260 registered variants, and 105 three-character
sub-branches.

### Depth Batch 4 (Implemented; Pending Independent Review)
See [DEPTH_BATCH4.md](DEPTH_BATCH4.md) for 15 L3-first families covering finite
relations and functions, partition hooks, binary quadratic forms, quadratic
integer rings, Gaussian integers, group algebras, free groups, complex power
series, gamma/beta functions, normed spaces, concentration bounds, Bayesian
decision theory, string algorithms, voting theory, and discrete-time control.
The collection now has 141 structure families, 290 registered variants, and 120
three-character sub-branches.

### Depth Batch 5 (Implemented; Pending Independent Review)
See [DEPTH_BATCH5.md](DEPTH_BATCH5.md) for 15 L3-first families covering
automata, Heyting algebras, modular forms, continued fractions, monomial
ideals, finite categories, linear groups, analytic inequalities, Lyapunov
stability, transport PDEs, interval maps, reflection groups, queueing models,
FTCS heat schemes, and combinatorial algorithms. The collection now has 156
structure families, 320 registered variants, and 135 three-character
sub-branches.

### Depth Batch 6 (Implemented; Pending Independent Review)
See [DEPTH_BATCH6.md](DEPTH_BATCH6.md) for 15 L3-first families covering
computational number theory, polynomial interpolation, cyclic modules, affine
groups, multivariate Taylor/Hessian classification, measure-preserving maps,
delay differential equations, Cesàro summability, 2D Fourier series, special
linear operators, projective planes, finite metric spaces, elliptic finite
differences, Hamiltonian mechanics, and quantum perturbation theory. The
collection now has 171 structure families, 350 registered variants, and 150
three-character sub-branches.

### L3 Upgrade Batch 1 (Implemented; Independently Reviewed)
See [L3_UPGRADE_BATCH1.md](L3_UPGRADE_BATCH1.md) for the first 21-family
upgrade from L2-only verification to canonical L3 solution steps. The batch
covers 43 variants, including inverse and error-detection framings, and raises
L3 coverage from 218 to 261 of 350 registered variants without changing specs,
answers, structure keys, or prompts.

### L3 Upgrade Batch 2 (Implemented; Independently Reviewed)
See [L3_UPGRADE_BATCH2.md](L3_UPGRADE_BATCH2.md) for the second 21-family
upgrade from L2-only verification to canonical L3 solution steps. The batch
covers 42 variants across forced oscillators, constrained optimization,
measure/probability, complex residues, special functions, ODE/PDE, dynamical
systems, recurrences, series, integral equations and transforms, operator
theory, calculus of variations, and geometry. L3 coverage rises from 261 to 303
of 350 registered variants without changing specs, answers, structure keys, or
prompts.

### L3 Upgrade Batch 3 (Implemented; Independently Reviewed)
See [L3_UPGRADE_BATCH3.md](L3_UPGRADE_BATCH3.md) for the final 21-family
upgrade, canonical JSON conversion of the six original pilot variants, and the
new global 350/350 L3 regression test. Every registered variant now emits
canonical verified steps and falls back to L2 without steps. The batch also
speeds exact Legendre orthogonality integration by about 13.7x while preserving
byte-identical outputs.

---

## Wave 3: Tier 2 Natural-Language & CoT Enrichment
**Goal:** Layer diverse natural-language word problems, "spot the error" tasks, and human-readable step-by-step reasoning traces over a curated high-value slice (e.g., 500k–2M rows) without bottlenecking Tier 1 throughput.

- [ ] Set up local open-weight model pipeline (7B–14B quantized on the 16 GB AMD GPU via `llama.cpp` Vulkan/ROCm) for bulk reframing & explanation generation.
- [ ] Enforce mandatory Tier 1 re-verification on every LLM-generated rewrite (final answer + intermediate equations/checkpoints); discard any failed trace.
- [ ] Optionally use a stronger open-weight frontier model selectively on the hardest difficulty tiers (`8`–`10`) where smaller local models cannot produce valid derivations.

### Wave 3B: Programmatic Multimodal Visual Track (Textbook Diagrams from `problem_spec`)
**Goal:** Produce a companion multimodal math dataset (SVG/PNG figures + concise prompts) rendered deterministically from `problem_spec` at \$0 marginal CPU cost—avoiding diffusion-model label/geometry hallucinations while keeping 100% exact verification.

- [x] Add deterministic diagram renderers (pure-Python SVG + Pillow PNG) for visually grounded families: coordinate geometry & convex hulls (`51`, `52`), graphs & random walks (`05+60`), LP feasible regions (`90`), number-line topology/measure/step-densities (`28`, `54`, `28+60`), divisor Hasse diagrams (`06`), and curves/finite-difference/physics schematics. See [MULTIMODAL_AND_PACKAGING.md](MULTIMODAL_AND_PACKAGING.md).
- [ ] Support both **illustrated** framings (text + matching diagram) and **diagram-required (`visual`)** framings (where coordinates, edge sets, or intervals live only in the rendered figure), graded by the exact same `problem_spec` verifier.
- [x] Pre-render diagrams for the starter **`1m_multimodal`** Hugging Face config, and ship the open-source `render_diagram(spec)` tool alongside the `10m` and `50m` text tiers so users who need larger multimodal sets can render exact matching figures locally from `problem_spec`.

Release presets (`1m_text`, `1m_multimodal`, `10m`, `50m`), shared-SQLite
chunk resume, native Hugging Face Image columns, and `audit-release` are
implemented; see [MULTIMODAL_AND_PACKAGING.md](MULTIMODAL_AND_PACKAGING.md).

---

## Release Presets & Build Order

To maximize both SFT and RLVR value while staying clean, balanced, and within free Hugging Face storage limits:

1. **Expand Wave 2 branches & depth first** (covering ~50–55 MSC2020 classes, multi-family depth for early-saturating branches, and `inverse` / `error_detection` framings).
2. **Complete the `L3` verified step-derivation pass** across computational families *before* bulk generation so every exported row carries independently verified intermediate steps (supporting both SFT and RLVR out of the box).
3. **Generate in 500k–1M chunks against one shared `dedup.sqlite`:** Each chunk runs `check-splits` and stratified RLVR checks, guaranteeing zero cross-chunk duplicates, global framing caps, and zero train/test leakage while controlling per-branch balance.
4. **Publish tiered Hugging Face presets + the open-source factory:**
   - **`1m_text` (~150 MB):** Tightly balanced across every active MSC2020 branch (indie/LoRA starter).
   - **`1m_multimodal`:** Pre-rendered programmatic textbook diagrams for all visually grounded rows in the 1M set, ready for VLM training.
   - **`10m` (`standard`) & `50m` (`scale`):** Deep multi-branch text + `L3` verified step archives for serious SFT, mid-training, and RLVR.
   - **Open-source `mathfactory`, `mathfactory_rlvr`, and `render_diagram(spec)` packages:** Gives large labs infinite on-the-fly RLVR generation and local diagram rendering for 10M/50M+ scales without hosting 1 TB of static PNGs.
5. **Stack additive tracks without regenerating L3 shards:** Add **`L4` Lean 4 formal theorem proofs** (dedicated proof-centric subset) and **Tier 2 local-GPU natural-language CoT** cleanly on top of the existing schema.

---

## Wave 4: Expansion Beyond Pure Mathematics (Code-Verifiable Sciences First)
**Goal:** Reuse the exact same generator + deterministic verifier + Parquet architecture for other formally verifiable domains before ever tackling empirical domains.

1. **Physics:** Classical mechanics, electromagnetism, thermodynamics, optics, relativity, quantum mechanics (unit-checked with `pint` + symbolic SymPy/ODE verification).
2. **Computer Science & Engineering:** Algorithms & complexity, formal languages/automata, digital logic/circuits, signal processing, control systems (verified via execution, property tests, and Z3).
3. **Chemistry:** Stoichiometry, chemical equilibria, thermochemistry, kinetics, molecular graph properties (verified via exact solvers + `RDKit`).
4. **Quantitative Biology:** Mendelian & population genetics, enzyme kinetics, biostatistics, bioinformatics sequence alignment/phylogenetics (strictly educational, deterministic quantitative problems).
5. **Empirical Domains (Future / Separate Pipeline):** History, geography, and qualitative sciences require citation/source-grounding verification rather than code solvers—kept cleanly separated from the formally verified suite.

---

## Repository & Release Notes

- **Version control:** The project currently uses a local Git repository on `main`. Generated datasets, local databases, model weights, caches, and secrets are excluded from Git.
- **GitHub Actions:** Deferred until the project is ready to publish on GitHub. A public repository can use standard GitHub-hosted runners without consuming private-repository minutes; confirm current GitHub terms when enabling CI. Until then, run the same tests locally.
- **Licensing direction:** Dual-license the code under `MIT OR Apache-2.0`. Select and document a separate license for the generated dataset before publication.
- **Model-assisted audits:** External models may review verifier behavior and suggest fixes, but every confirmed bug must become a deterministic regression test. Model-audit output is not included as Tier 1 dataset content or used as training data by default.
