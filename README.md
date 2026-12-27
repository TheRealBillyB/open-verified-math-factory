# Open Verified Math Dataset

Code and deterministic verification tooling for generating a clean, diverse,
machine-verified synthetic mathematics dataset.

## Documentation

- [Project overview](docs/README.md)
- [Technical architecture](docs/ARCHITECTURE.md)
- [Implementation roadmap](docs/ROADMAP.md)

## Repository Scope

This repository versions the source code, tests, configuration, documentation,
and verification tooling needed to reproduce and audit the dataset. Generated
datasets, local databases, model weights, caches, secrets, and other large or
local-only artifacts are intentionally excluded through `.gitignore`.

The central quality rule is that every accepted dataset row must pass an
independent deterministic verifier. Generated artifacts should remain
reproducible from versioned code, configuration, and recorded seeds.
