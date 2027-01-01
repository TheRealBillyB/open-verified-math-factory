# Open Verified Math Factory (`open-verified-math-factory`)

Deterministic synthetic mathematics dataset factory, zero-`eval` RLVR verifier (`mathfactory_rlvr`), and programmatic textbook diagram renderer (`render_diagram`) powering the **[Open Verified Math](https://huggingface.co/datasets/TheRealBillyB/open-verified-math)** dataset on Hugging Face.

- **Dataset (Hugging Face):** [TheRealBillyB/open-verified-math](https://huggingface.co/datasets/TheRealBillyB/open-verified-math) — **12,011,801** L3-verified rows live now across `1m_text` (1,000,804 rows), `1m_multimodal` (1,000,997 rows + native PNG/SVG diagrams), and `10m` (10,010,000 rows, ~1.72 GB Parquet, 0 overlap); `50m` preset generating next.
- **Coverage:** **60 / 60** mathematical MSC2020 top-level branches, **150** three-character sub-branches, **171** structure families, **350** registered variants (symbolic, word-problem, inverse, and error-detection framings, plus multi-branch bridges).
- **Verification:** **350 / 350 (100%)** emit independently verified canonical JSON `solution_steps` (`L3_STEPS_SYMBOLIC`) using exact rational arithmetic, SymPy, and Z3—with zero `eval(...)` or `sp.sympify(...)` in verifiers, clean `L2_ANSWER_SYMBOLIC` fallback, and **4,761** passing automated tests.
- **Deduplication & Anti-Leakage:** Three-layer persistent SQLite deduplication (exact SHA-256, 64-bit SimHash, AST-canonical `structure_hash`) with structure-locked `train`/`test` splits (`0` structural overlap).
- **Programmatic Diagrams:** Pure-Python deterministic SVG + fast Pillow PNG rendering from `problem_spec` across 25 visual task types (48 variants), anti-spoiler by construction.

## Quick Start

```powershell
uv sync --group dev
uv run pytest
uv run mathfactory selftest --samples 1000
```

### Generate & Audit a Release Preset

```powershell
# Balanced 1M full-MSC2020 text dataset (resumable on shared SQLite)
uv run mathfactory preset 1m_text --output ./release --workers 12
uv run mathfactory audit-release ./release/data/1m_text --rlvr-samples 1000

# 1M multimodal dataset with embedded native Hugging Face Image PNG + SVG diagrams
uv run mathfactory preset 1m_multimodal --output ./release --workers 12
uv run mathfactory audit-release ./release/data/1m_multimodal --rlvr-samples 1000
```

Available presets: `1m_text`, `1m_multimodal`, `10m`, and `50m` (use `--target-rows` for custom sizes or dry runs).

### RLVR Verification & Diagram Rendering API

```python
from mathfactory import render_diagram_png, render_diagram_svg, supports_diagram
from mathfactory_rlvr import verify_answer

# Grade candidate final answer (L2) or full canonical derivation steps (L3)
ok_l2 = verify_answer(row, candidate_answer=row["final_answer"])
ok_l3 = verify_answer(row, candidate_answer=row["final_answer"], steps=row["solution_steps"])

# Deterministically render a textbook figure from problem_spec
if supports_diagram(spec):
    svg = render_diagram_svg(spec)
    png_bytes = render_diagram_png(spec)
```

## Documentation

- [Project overview](docs/README.md)
- [Technical architecture](docs/ARCHITECTURE.md)
- [Implementation roadmap](docs/ROADMAP.md)
- [Multimodal diagrams & HF preset packaging](docs/MULTIMODAL_AND_PACKAGING.md)
- [L3 upgrade milestone (350/350)](docs/L3_UPGRADE_BATCH3.md)
- [Depth Batch 6 (150 sub-branches)](docs/DEPTH_BATCH6.md)
- [Development guide](docs/DEVELOPMENT.md)
- [Contributing guidelines](docs/CONTRIBUTING.md)
- [Dataset card reference](docs/DATASET_CARD.md)
- [Licensing & third-party inventory](docs/LICENSING.md)
- [1M SQLite dedup benchmark](benchmarks/results/dedup_1m.json)

<details>
<summary>All wave, depth, and L3 batch audit reports</summary>

- [Phase 0 status](docs/PHASE0_STATUS.md) · [Framing & verification](docs/FRAMING_AND_VERIFICATION.md) · [Persistent dedup](docs/PERSISTENT_DEDUP.md)
- Wave 1: [Batch 1](docs/WAVE1_BATCH1.md) · [Batch 2](docs/WAVE1_BATCH2.md) · [Batch 3](docs/WAVE1_BATCH3.md)
- Wave 2: [Batch 1](docs/WAVE2_BATCH1.md) · [Batch 2](docs/WAVE2_BATCH2.md) · [Batch 3](docs/WAVE2_BATCH3.md) · [Batch 4 (60/60 MSC)](docs/WAVE2_BATCH4.md)
- Depth Passes: [Batch 1](docs/DEPTH_BATCH1.md) · [Batch 2](docs/DEPTH_BATCH2.md) · [Batch 3](docs/DEPTH_BATCH3.md) · [Batch 4](docs/DEPTH_BATCH4.md) · [Batch 5](docs/DEPTH_BATCH5.md) · [Batch 6 (150 sub-branches)](docs/DEPTH_BATCH6.md)
- L3 Upgrades: [Batch 1](docs/L3_UPGRADE_BATCH1.md) · [Batch 2](docs/L3_UPGRADE_BATCH2.md) · [Batch 3 (350/350)](docs/L3_UPGRADE_BATCH3.md)

</details>

## Repository Scope

This repository versions source code, tests, configuration, documentation, and verification tooling. Generated Parquet shards, local SQLite databases, caches, and secrets are excluded through `.gitignore`.

## License & Support

- **Code (`mathfactory`, `mathfactory_rlvr`):** [Apache License 2.0](LICENSE), Copyright 2026 **TheRealBillyB**.
- **Datasets and documentation:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA), Copyright 2026 **TheRealBillyB**.
- **Notices:** See [NOTICE](NOTICE) and [docs/LICENSING.md](docs/LICENSING.md).
- **Support this work:** If you find this factory or dataset useful, you can support ongoing open verified STEM dataset development via [GitHub Sponsors](https://github.com/sponsors/TheRealBillyB).
