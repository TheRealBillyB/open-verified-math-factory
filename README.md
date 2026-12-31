# Open Verified Math Dataset

Code and deterministic verification tooling for generating a clean, diverse,
machine-verified synthetic mathematics dataset.

**Status:** Wave 1 complete; Wave 2 Batches 1–3 and L3 Upgrade Batches 1–3 reviewed. Wave 2 Batch 4, Depth Batches 1–6, and the multimodal/preset packaging milestone are implemented and pending external review. The factory now has 350/350 variants (100%) verified at L3 with clean L2 fallback.

## Documentation

- [Project overview](docs/README.md)
- [Technical architecture](docs/ARCHITECTURE.md)
- [Implementation roadmap](docs/ROADMAP.md)
- [Phase 0 status and limitations](docs/PHASE0_STATUS.md)
- [Development guide](docs/DEVELOPMENT.md)
- [Contributing guidelines](docs/CONTRIBUTING.md)
- [Draft dataset card](docs/DATASET_CARD.md)
- [Framing-independent verification design](docs/FRAMING_AND_VERIFICATION.md)
- [Wave 1 Batch 1](docs/WAVE1_BATCH1.md)
- [Wave 1 Batch 2](docs/WAVE1_BATCH2.md)
- [Wave 1 Batch 3](docs/WAVE1_BATCH3.md)
- [Wave 2 Batch 1](docs/WAVE2_BATCH1.md)
- [Wave 2 Batch 2](docs/WAVE2_BATCH2.md)
- [Wave 2 Batch 3](docs/WAVE2_BATCH3.md)
- [Wave 2 Batch 4](docs/WAVE2_BATCH4.md)
- [Depth Batch 1](docs/DEPTH_BATCH1.md)
- [Depth Batch 2](docs/DEPTH_BATCH2.md)
- [Depth Batch 3](docs/DEPTH_BATCH3.md)
- [Depth Batch 4](docs/DEPTH_BATCH4.md)
- [Depth Batch 5](docs/DEPTH_BATCH5.md)
- [Depth Batch 6](docs/DEPTH_BATCH6.md)
- [L3 Upgrade Batch 1](docs/L3_UPGRADE_BATCH1.md)
- [L3 Upgrade Batch 2](docs/L3_UPGRADE_BATCH2.md)
- [L3 Upgrade Batch 3](docs/L3_UPGRADE_BATCH3.md)
- [Multimodal diagrams and preset packaging](docs/MULTIMODAL_AND_PACKAGING.md)
- [Persistent dedup recommendation](docs/PERSISTENT_DEDUP.md)
- [Licensing options and decision register](docs/LICENSING.md)
- [1M dedup benchmark result](benchmarks/results/dedup_1m.json)

## Quick Start

```powershell
uv sync --group dev
uv run pytest
uv run mathfactory selftest --samples 1000
uv run mathfactory generate --count 25 --workers 1
```

Generated Parquet shards go under the ignored `outputs/` directory. Small
generation manifests go under `audits/generation/` and may be committed.

## Repository Scope

This repository versions source code, tests, configuration, documentation, and
verification tooling. Generated datasets, local databases, model weights,
caches, secrets, and other large or local-only artifacts are excluded through
`.gitignore`.

The central quality rule is that every accepted dataset row must pass an
independent deterministic verifier. Generated artifacts should remain
reproducible from versioned code, configuration, and recorded seeds. Audit
manifests document runs; they do not replace independent testing of verifier
correctness.

## License

- **Code:** [Apache License 2.0](LICENSE), Copyright 2026 TheRealBillyB.
- **Datasets and documentation:** [Creative Commons Attribution 4.0
  International](LICENSE-DATA), Copyright 2026 TheRealBillyB.
- **Notices:** see [NOTICE](NOTICE) and the third-party inventory in
  [docs/LICENSING.md](docs/LICENSING.md).
