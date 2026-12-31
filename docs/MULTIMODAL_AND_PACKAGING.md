# Multimodal Diagrams and Hugging Face Packaging

**Status:** Implemented; pending independent review.

## Deterministic Diagram Renderer

The public `mathfactory.diagrams` API is re-exported from `mathfactory`:

```python
from mathfactory import (
    supports_diagram,
    supported_diagram_task_types,
    render_diagram_svg,
    render_diagram_png,
    render_diagram,
)

svg_text = render_diagram_svg(problem_spec)
png_bytes = render_diagram_png(problem_spec)
payload = render_diagram(problem_spec, fmt="png")
```

- SVG generation is pure Python, has an explicit `720 x 540` viewBox, and is
  byte-identical across runs.
- PNG generation lazily uses Pillow (`pillow>=10.0`) with the same scene
  primitives, producing byte-identical output without matplotlib startup or
  memory overhead.
- `supported_diagram_task_types()` returns 25 canonical task types covering
  48 registered variants (including inverse channel-flow and composite-
  conduction variants).
- Across the supported variants, measured PNG rendering averaged about
  **5.2 ms** per diagram, with a worst observed renderer around **7.1 ms**.
- Every supported renderer is covered by determinism, valid-PNG,
  valid-SVG, non-mutation, and anti-spoiler tests.
- Reciprocal directed network-flow edges are split into parallel arrows with
  per-direction capacity labels; source and sink rings are green and red.
  LP constraint labels sit on a perpendicular white halo clear of the
  boundary line.

### Anti-Spoiler Boundary

The renderer receives only `problem_spec`, never `final_answer`. It does not
compute or display answers:

- no LP optimum or objective-level highlighting;
- no network-flow values or min cuts;
- no tangent lines, intersection points, or convergence values;
- no Hamming syndromes, lattice join/meet values, automaton traces, or
  classification labels;
- no composite flux, interface temperatures, or recovered missing parameters;
- no FTCS future values.

Only input geometry, graph/automata structure, boundary data, step functions,
and schematic labels are drawn.

### Visual Coverage

Geometry and polytopes: triangle double area, convex-hull points, circle
geometry, lattice polytopes, and 2D/3D reflection isometry.

Graphs and discrete structures: random walks, weighted spanning-path graphs,
Turán vertex orderings, network-flow capacities, finite automata, divisibility
lattices, and finite lattice Hasse diagrams.

Number lines and densities: interval unions, open/closed interval topology,
and step-density events.

Analysis and physics: LP constraint boundaries, plane curves, curve pairs,
quadrature panels, layered thermal walls, parallel-plate channels, elliptic
finite-difference grids, and FTCS initial/boundary grids.

## Schema 2.1.0

`storage.DATASET_SCHEMA` now includes:

- `has_diagram: bool` (non-null),
- `diagram_svg: string` (nullable),
- `diagram_png: struct<bytes: binary, path: string>` (nullable).

`SCHEMA_VERSION` is `2.1.0`. The schema metadata includes Hugging Face's
`Image()` feature declaration for `diagram_png`, and the struct layout is the
native Hugging Face Datasets Image Parquet representation. PNG bytes are
embedded directly with `path = null`; text rows leave all diagram fields null.

## Release Presets

CLI examples:

```bash
mathfactory preset 1m_text --output ./release --target-rows 3500
mathfactory preset 1m_multimodal --output ./release --target-rows 1000
mathfactory preset 10m --output ./release --chunk-size 500000
mathfactory preset 50m --output ./release --run-id scale-run
```

Named presets are `1m_text`, `1m_multimodal`, `10m`, and `50m`. `--target-rows`
provides fast dry runs, and `--chunk-size` defaults to 500,000 attempts.

Each preset uses one shared `<preset>.dedup.sqlite`. Chunk runs use
per-run-ID SQLite resume, while preset plans record the target, seed,
allocation, and completed chunks. Interrupted chunks are resumed without
duplicating already-published rows. Attempts are allocated evenly across
structure families and then their variants; saturated families are excluded
from subsequent allocations so their budget flows to active families.

Final files are split by structure-aware train/test assignment and written as
ZSTD Parquet:

```text
data/<preset>/train-00000-of-NNNNN.parquet
data/<preset>/test-00000-of-NNNNN.parquet
```

## Release Auditor

```bash
mathfactory audit-release ./release/data/1m_multimodal --rlvr-samples 1000
```

The auditor verifies:

- every Parquet file is non-empty and schema-compatible;
- train/test structure-hash overlap is exactly zero;
- a deterministic stratified `mathfactory_rlvr` sample across all present
  families reaches L3;
- every sampled multimodal row has valid PNG magic/image data and well-formed
  SVG XML;
- text rows do not carry diagram payloads, and multimodal rows are complete.

It writes `release_manifest.json`, `dataset_card.yaml`, and a Hugging Face
`README.md` with YAML `configs` metadata and exact per-branch, per-split,
per-difficulty, and per-verification-level counts.

## Temporary Dry-Run Results

Both required dry runs were executed through the CLI using temporary
directories, audited, and then removed.

| Preset | Rows | Variants | Attempts | Diagrams | Split overlap | RLVR L3 | Diagram validation | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1m_text --target-rows 3500` | 3,500 | 350 | 3,639 | 0 | 0 | 1,000/1,000 | n/a | 304.8 rows/s |
| `1m_multimodal --target-rows 1000` | 1,000 | 48 | 1,035 | 1,000 | 0 | 1,000/1,000 | 1,000 PNG + 1,000 SVG | 111.1 diagrams/s |

Attempt counts exceed target rows where deduplication/top-up attempts were
needed; the target is the number of published rows. Both final releases
contained one train shard and one test shard. All rows were
`L3_STEPS_SYMBOLIC`.

Representative sample PNGs were saved outside the repository in
`<temp>/opencode\diagram_samples\` for visual
review: triangle area, network flow, interval topology, linear program,
composite conduction, quadrature error, divisibility lattice, automata
language, and 3D reflection isometry.

## Release Licensing

The 1.0.0 release uses **Apache-2.0** for the `mathfactory` and
`mathfactory_rlvr` code and **CC-BY-4.0** for datasets, generated data, and
documentation, Copyright 2026 **TheRealBillyB**. Release cards generated by
`audit-release` include `license: cc-by-4.0` and an attribution/citation section
crediting TheRealBillyB. See [LICENSING.md](LICENSING.md), [LICENSE](../LICENSE),
[LICENSE-DATA](../LICENSE-DATA), and [NOTICE](../NOTICE).

## Validation

- Ruff formatting and lint pass.
- Full synchronous pytest passes: **4,761 tests**, including reciprocal-edge
  and LP-label visual regressions and release licensing metadata.
- No `eval(...)` or `sp.sympify(...)` is used in `verifiers/` or `diagrams/`.
- Package build succeeds.
- Temporary release directories are deleted after audit; only the requested
  visual samples remain outside the repository.
