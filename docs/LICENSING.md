# Licensing Options and Decision Register

**Status:** No license has been selected. This repository is local and marked
`Private :: Do Not Upload`. Until a license is added, default copyright rules
apply; do not assume that others have permission to copy, modify, or redistribute
the code or generated data.

This document keeps the decision open. It is general project information, not
legal advice.

## Code License Candidates

| Candidate | Main characteristics | Practical trade-off |
|---|---|---|
| `MIT` | Short, permissive, attribution/license notice | Minimal conditions; no express patent grant |
| `Apache-2.0` | Permissive, express patent grant, notice requirements | More text and compliance requirements than MIT |
| `MIT OR Apache-2.0` | Recipient chooses either license | Common Rust-style dual license; maximizes compatibility |
| `BSD-2-Clause` / `BSD-3-Clause` | Permissive; 3-clause adds non-endorsement | Similar simplicity to MIT with different conditions |
| `ISC` / `0BSD` | Very permissive, minimal conditions | Less common in some ecosystems; different notice text |
| `Unlicense` | Public-domain dedication with fallback permission | May not be recognized identically in every jurisdiction |
| `MPL-2.0` | File-level weak copyleft | Modified MPL-covered files must remain available under MPL |
| `EPL-2.0` / `EUPL-1.2` | Weak-to-moderate copyleft with patent terms | More compatibility and distribution obligations than permissive licenses |
| `LGPL-3.0-or-later` | Library-oriented weak copyleft | More obligations around relinking and corresponding source |
| `GPL-3.0-or-later` | Strong copyleft for distributed derivatives | Derivative distributions generally must use the same freedoms |
| `AGPL-3.0-or-later` | Network-use copyleft | Network deployment can trigger source-sharing obligations |

The current architectural preference is `MIT OR Apache-2.0`, but it is **not
yet adopted**. Selecting it later requires adding the canonical license texts,
a README notice, package metadata, and any desired per-file notices.

## Dataset and Database License Candidates

| Candidate | Attribution? | Share-alike? | Notes |
|---|---:|---:|---|
| `CC0-1.0` | No | No | Public-domain dedication with fallback permissions; minimal friction |
| `CC-BY-4.0` | Yes | No | Common attribution license for creative and educational content |
| `CC-BY-SA-4.0` | Yes | Yes | Adaptations must remain under the same license |
| `ODC-BY-1.0` | Yes | No | Attribution license designed for databases |
| `ODbL-1.0` | Yes | Yes | Database-focused copyleft license |
| `PDDL-1.0` | No | No | Public-domain dedication designed for data/databases |
| `CDLA-Permissive-2.0` | Yes | No | Linux Foundation license designed for data |

A dataset license and a code license can be selected independently. Mathematical
facts themselves may be treated differently from creative expression or database
rights across jurisdictions, so obtain qualified advice if that distinction is
important to the release.

## Documentation License Candidates

- `CC0-1.0` for minimal restrictions.
- `CC-BY-4.0` for attribution.
- The same license as the code if the project prefers a single license.

## Third-Party Components

Direct runtime dependencies currently declared by the project:

| Component | Declared upstream license |
|---|---|
| SymPy | BSD-3-Clause |
| Z3 solver / `z3-solver` | MIT |
| Apache Arrow / PyArrow | Apache-2.0 |

Development-only tools include pytest (MIT) and Ruff (MIT). Transitive
dependencies and their notices must be inventoried again before a binary or
source distribution is published.

## Decision Checklist

Before publication:

1. Select a code license and add its canonical text.
2. Select a dataset/database license and record it in the dataset card.
3. Decide whether documentation uses the code license or a separate license.
4. Add copyright holder naming and any required notices.
5. Generate a complete third-party license inventory from the locked environment.
6. Confirm that model-assisted audit workflows and any Tier 2 provenance records
   comply with the relevant providers' terms.
