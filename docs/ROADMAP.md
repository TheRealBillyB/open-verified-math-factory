# Implementation Roadmap

This project uses a **breadth-first, iterative wave strategy**: build a rock-solid core engine first, ship a balanced multi-branch v1 early to verify quality and get community feedback, then expand breadth across all MSC2020 sub-branches and deepen each branch until measurable diminishing returns.

---

## Phase 0: Core Factory Harness (Build First)
**Goal:** Build and test the reusable infrastructure before writing dozens of branch generators.

**Status:** Functional baseline implemented on 2026-12-27. See
[PHASE0_STATUS.md](PHASE0_STATUS.md) for verification results and limitations;
persistent deduplication is required before Wave 1 scale.

- [x] Repository skeleton (`src/mathfactory/`): CLI runner, worker pool (scaled for 24 CPU cores), deterministic seeding, structured logging.
- [x] `ProblemGenerator` & `Verifier` plugin registry + automated self-test runner. `mathfactory generate` runs a 1,000-case preflight per generator by default (`--skip-selftest` is available for development).
- [x] Verification harness supporting `L2_ANSWER_SYMBOLIC` (SymPy / exact arithmetic; Z3 integration deferred) and `L3_STEPS_SYMBOLIC` (step-by-step equivalence checking).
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

### Batch 3 (Implemented; Pending External Review)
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

---

## Wave 2: Full MSC2020 Coverage & Depth Passes (Target: Multi-Million → 10M+ Rows)
**Goal:** Expand across the long tail of specialized MSC2020 branches and sub-branches, lift temporary soft caps, and deepen rich branches until automatic saturation triggers.

- [ ] Expand to remaining MSC2020 top-level classes and specialized sub-branches (e.g., Category Theory `18`, Algebraic Geometry `14`, Functional Analysis `46`, Operator Theory `47`, Calculus of Variations `49`, Dynamical Systems & Ergodic Theory `37`, Special Functions `33`, Integral Equations `45`, etc.).
- [ ] Add `L4_FORMAL_PROOF` (Lean 4) generators/checkers for proof-centric branches where symbolic CAS alone isn't enough (abstract algebra, real analysis, topology, logic).
- [ ] Scale **Cross-Branch Bridge** library (3-way compositions across algebra, analysis, probability, and discrete math).
- [ ] Run depth passes per branch, stopping each generator automatically once its novelty yield flattens (diminishing returns).

---

## Wave 3: Tier 2 Natural-Language & CoT Enrichment
**Goal:** Layer diverse natural-language word problems, "spot the error" tasks, and human-readable step-by-step reasoning traces over a curated high-value slice (e.g., 500k–2M rows) without bottlenecking Tier 1 throughput.

- [ ] Set up local open-weight model pipeline (7B–14B quantized on the 16 GB AMD GPU via `llama.cpp` Vulkan/ROCm) for bulk reframing & explanation generation.
- [ ] Enforce mandatory Tier 1 re-verification on every LLM-generated rewrite (final answer + intermediate equations/checkpoints); discard any failed trace.
- [ ] Optionally use a stronger open-weight frontier model selectively on the hardest difficulty tiers (`8`–`10`) where smaller local models cannot produce valid derivations.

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
