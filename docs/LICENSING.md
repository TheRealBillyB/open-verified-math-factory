# Licensing and Attribution

**Status:** Licenses adopted for the 1.0.0 release.

- **Code:** Apache License 2.0 (`Apache-2.0`), Copyright 2026
  **TheRealBillyB**. See [LICENSE](../LICENSE).
- **Datasets, generated data, documentation, and dataset cards:** Creative
  Commons Attribution 4.0 International (`CC-BY-4.0`), Copyright 2026
  **TheRealBillyB**. See [LICENSE-DATA](../LICENSE-DATA).
- **Notices:** [NOTICE](../NOTICE) records the copyright and license split.

This document is project information, not legal advice.

## Code License

The `mathfactory` and `mathfactory_rlvr` packages, tests, build
configuration, and supporting source code are licensed under the Apache
License, Version 2.0. The canonical license text is included in
[LICENSE](../LICENSE). The license includes an express patent grant and
requires preservation of copyright and NOTICE attribution when
redistributing the software.

## Dataset and Documentation License

Generated datasets, exported Parquet/JSON/CSV artifacts, dataset cards,
rendered diagrams, documentation, and other non-code content are licensed
under CC BY 4.0. Reusers must provide appropriate credit to
**TheRealBillyB**, link to the license, and indicate whether changes were
made.

Suggested attribution:

> TheRealBillyB (2026), Open Verified Math Dataset. Licensed under CC BY 4.0.

The full legalcode is referenced from [LICENSE-DATA](../LICENSE-DATA) and is
available at <https://creativecommons.org/licenses/by/4.0/legalcode>.

## Generated Release Cards

`mathfactory audit-release` writes `license: cc-by-4.0` into the generated
`dataset_card.yaml` and Hugging Face `README.md` YAML frontmatter. The card
also includes an attribution/citation section crediting TheRealBillyB and
notes that the `mathfactory` / `mathfactory_rlvr` code is Apache-2.0.

## Third-Party License Inventory

The following inventory reflects the package versions locked in `uv.lock` for
the 1.0.0 release. Lockfile versions are authoritative; regenerate this table
when dependencies change.

### Runtime

| Component | Locked version | License |
|---|---:|---|
| Pillow | 13.0.0 | MIT-CMU |
| PyArrow / Apache Arrow | 27.0.0 | Apache-2.0 |
| SymPy | 1.14.0 | BSD-3-Clause |
| mpmath | 1.3.0 | BSD-3-Clause |
| z3-solver | 5.5.0.0 | MIT |

### Development and transitive

| Component | Locked version | License |
|---|---:|---|
| colorama | 0.4.6 | BSD-3-Clause |
| coverage | 7.18.1 | Apache-2.0 |
| iniconfig | 2.3.1 | MIT |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pluggy | 1.7.0 | MIT |
| Pygments | 2.21.1 | BSD-2-Clause |
| pytest | 9.2.0 | MIT |
| pytest-cov | 7.1.0 | MIT |
| Ruff | 0.17.8 | MIT |

Pillow is used for deterministic PNG rendering and is distributed under the
MIT-CMU license. The upstream license texts and notices remain with their
respective projects and installed distributions.

## Attribution Checklist for Redistribution

1. Retain [LICENSE](../LICENSE), [LICENSE-DATA](../LICENSE-DATA), and
   [NOTICE](../NOTICE) in source distributions.
2. Credit **TheRealBillyB (2026)** for the code and/or dataset as
   applicable.
3. State that code is Apache-2.0 and datasets/documentation are CC BY 4.0.
4. Indicate any modifications made to the licensed material.
5. Preserve third-party license notices when redistributing bundled
   dependencies.
