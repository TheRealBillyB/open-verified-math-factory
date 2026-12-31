# Open Verified Math Dataset (`MathDataset`)

**Status:** Wave 1 complete; Wave 2 Batches 1–3 and L3 Upgrade Batches 1–3 reviewed. Wave 2 Batch 4, Depth Batches 1–6, and the multimodal/preset packaging milestone are implemented and pending external review. The factory now has 350/350 variants (100%) verified at L3 with clean L2 fallback.
**Last Updated:** 2026-12-31
**Target Platform:** Hugging Face Datasets (Parquet + bundled deterministic verifier suite)

## 1. Vision
Build the largest, cleanest, most diverse **machine-verified** mathematical problem and reasoning dataset available to the open-source AI community—spanning the full breadth of mathematics (indexed by **MSC2020**), plus multi-branch synthesis problems, and eventually expanding into other code-verifiable sciences.

Most public math datasets are noisy web scrapes heavily skewed toward high-school algebra and contest problems. This project takes the opposite approach: **programmatic generation + deterministic code verification**, so every single problem, answer, and derivation step is mathematically guaranteed to be valid before it ever touches the dataset.

## 2. Core Rules (Non-Negotiable)
1. **Zero unverified rows:** Every record must pass an independent, deterministic verifier (SymPy, Z3, SciPy/exact arithmetic, Lean 4, or a domain-specific solver) before entering storage.
2. **Breadth first, then depth in waves:** Cover as many branches and sub-branches of mathematics as possible using temporary soft caps, then deepen each branch until it hits measurable diminishing returns.
3. **Controlled variation, zero bloat:** Eliminate exact/near-exact duplicates and cap structurally identical math problems to a small number of distinct framings (e.g. 3–5), teaching surface invariance ("apples vs. oranges") without flooding the dataset with reskinned templates.
4. **Clean, open provenance:** Built with deterministic code generators and permissively licensed open-weight tooling so the dataset and verifier suite can be freely shared and trained on by the open-source community (no closed-API anti-distillation contamination or proprietary training-data reconstruction).
5. **Dual-purpose output (SFT + RLVR):** Ship both clean worked derivations *and* a fast, standalone deterministic verifier suite so labs can use the dataset for supervised fine-tuning **and** reinforcement learning with verifiable rewards (RLVR).

## 3. Target Hardware & Budget Profile
The pipeline is explicitly designed to run cheaply on a single consumer workstation:
- **CPU:** 24-core Intel Core Ultra 9 285 (primary engine for programmatic generation, symbolic solving, step checking, and canonical deduplication at \$0 marginal cost)
- **RAM:** 64 GB
- **GPU:** 16 GB AMD GPU (optional local open-weight 7B–14B inference via Vulkan/ROCm `llama.cpp` for natural-language phrasing and word-problem enrichment)
- **API Budget:** Minimal—use a frontier coding model (e.g., Amazon Ergo) to **build and test the generator/verifier software factory**, not to burn tokens generating millions of individual rows.

## 4. Document Map
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full technical design: two-tier factory, generator/verifier plugin interface, step verification, AST deduplication, saturation detection, Parquet schema, and Hugging Face layout.
- **[ROADMAP.md](ROADMAP.md)** — Phased implementation plan from the core harness (Phase 0) through MSC2020 breadth-first waves, cross-branch bridges, validation, and expansion into code-verifiable sciences.
- **[WAVE1_BATCH1.md](WAVE1_BATCH1.md)** — Implemented Wave 1 Batch 1 families, spec schemas, verification levels, and smoke results.
- **[WAVE1_BATCH2.md](WAVE1_BATCH2.md)** — Implemented Wave 1 Batch 2 families, bridges, verification levels, and smoke results.
- **[WAVE1_BATCH3.md](WAVE1_BATCH3.md)** — Implemented Wave 1 Batch 3 families, bridges, verification levels, and smoke results.
- **[WAVE2_BATCH1.md](WAVE2_BATCH1.md)** — Wave 2 Batch 1 specialized families, bridges, and smoke results.
- **[WAVE2_BATCH2.md](WAVE2_BATCH2.md)** — Wave 2 Batch 2 mathematical-physics/algebra families, bridges, and smoke results.
- **[WAVE2_BATCH3.md](WAVE2_BATCH3.md)** — Wave 2 Batch 3 final broad-coverage family, deep siblings, inverse/error-detection framings, and smoke results.
- **[WAVE2_BATCH4.md](WAVE2_BATCH4.md)** — Wave 2 Batch 4 final 11 MSC2020 branches, three bridges, L3-first verification, and smoke results.
- **[DEPTH_BATCH1.md](DEPTH_BATCH1.md)** — First 15 computational sub-branch depth families across MSC 11, 15, 26, 60, and 62.
- **[DEPTH_BATCH2.md](DEPTH_BATCH2.md)** — Sixteen L3-first sub-branch families across 05B/05C, 11B/11N, 13P, 15B, 20D, 26C, 34B, 35L, 51N, 60G, 62E, 65D, 65F, and 90B.
- **[DEPTH_BATCH3.md](DEPTH_BATCH3.md)** — Fifteen L3-first families across 03C, 06B, 11C, 11G, 12F, 14Q, 20C, 30C, 34C, 35J, 42C, 52B, 53C, 62H, and 65L, plus Depth Batch 2 quick polish.
- **[DEPTH_BATCH4.md](DEPTH_BATCH4.md)** — Fifteen L3-first families across 03E, 05E, 11E, 11R, 13F, 16S, 20F, 30B, 33B, 46B, 60F, 62C, 68R, 91B, and 93C, plus Batch 3 anti-spoiler and prose fixes.
- **[DEPTH_BATCH5.md](DEPTH_BATCH5.md)** — Fifteen L3-first families across 03D, 06D, 11F, 11J, 14M, 18A, 20G, 26D, 34D, 35F, 37E, 51F, 60K, 65M, and 68W, plus Batch 4 prompt formatting fixes.
- **[DEPTH_BATCH6.md](DEPTH_BATCH6.md)** — Fifteen L3-first families across 11Y, 13B, 16D, 20E, 26E, 28D, 34K, 40C, 42B, 47B, 51A, 54E, 65N, 70H, and 81Q, reaching 150 three-character sub-branches, plus Batch 5 payload/wording fixes.
- **[L3_UPGRADE_BATCH1.md](L3_UPGRADE_BATCH1.md)** — First 21-family L3 upgrade, moving 43 older variants from L2-only to verified canonical steps and reaching 261/350 L3 variants.
- **[L3_UPGRADE_BATCH2.md](L3_UPGRADE_BATCH2.md)** — Second 21-family L3 upgrade, moving 42 older variants to verified canonical steps and reaching 303/350 L3 variants.
- **[L3_UPGRADE_BATCH3.md](L3_UPGRADE_BATCH3.md)** — Final 21-family L3 upgrade, canonical pilot steps, and the global 350/350 (100%) L3 milestone with clean L2 fallback.
- **[MULTIMODAL_AND_PACKAGING.md](MULTIMODAL_AND_PACKAGING.md)** — Deterministic SVG/Pillow textbook diagrams, schema 2.1.0 native Hugging Face Image columns, resumable release presets, and the release auditor.
- **[PHASE0_STATUS.md](PHASE0_STATUS.md)** — Implemented baseline, verification results, and limitations to resolve before scale.
- **[DEVELOPMENT.md](DEVELOPMENT.md)** — Local setup, commands, quality gates, and generated-file policy.
- **[DATASET_CARD.md](DATASET_CARD.md)** — Draft publication documentation; statistics remain pending, with CC-BY-4.0 adopted for the dataset.
- **[FRAMING_AND_VERIFICATION.md](FRAMING_AND_VERIFICATION.md)** — Proposed spec-first contract for multiple framings and Tier 2 rewrites.
- **[PERSISTENT_DEDUP.md](PERSISTENT_DEDUP.md)** — Recommended SQLite-backed dedup design and benchmark gate before Wave 1.
- **[LICENSING.md](LICENSING.md)** — Adopted Apache-2.0 code and CC-BY-4.0 data/documentation licenses, plus the third-party inventory.

## 5. Quick Handoff Note for AI Coding Partners
If you are implementing this project:
1. Read `ARCHITECTURE.md` and `ROADMAP.md` in full before writing code.
2. Start with **Phase 0 (Core Harness)**—get the plugin interface, verifier contract, canonical AST deduplicator, split-leakage guard, and Parquet exporter rock-solid with unit tests before scaling generator volume.
3. Never weaken a verifier to increase throughput. A smaller 100%-correct generator is strictly better than a faster generator with 1% silent errors.
4. Keep generators **deterministic by seed** so any problem can be reproduced, audited, or regenerated on a held-out RL seed.
