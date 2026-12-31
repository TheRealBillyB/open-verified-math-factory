"""Post-generation release auditing for Parquet presets and multimodal rows."""

from __future__ import annotations

import io
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pyarrow.parquet as pq
from PIL import Image

from .audit import utc_timestamp
from .models import SCHEMA_VERSION
from .registry import create_generator
from .storage import DATASET_SCHEMA

_AUDIT_COLUMNS = [
    "id",
    "split",
    "tier",
    "msc_primary",
    "msc_codes",
    "branch_name",
    "is_cross_branch",
    "difficulty",
    "framing_type",
    "problem",
    "problem_spec",
    "spec_hash",
    "solution_steps",
    "final_answer",
    "answer_format",
    "verification_level",
    "verifier_id",
    "generator_id",
    "seed",
    "structure_hash",
    "provenance",
    "has_diagram",
    "diagram_svg",
    "diagram_png",
]


def _validate_schema(path: Path) -> None:
    parquet = pq.ParquetFile(path)
    if parquet.metadata is None or parquet.metadata.num_rows < 1:
        raise ValueError(f"empty Parquet shard: {path}")
    schema = parquet.schema_arrow
    missing = set(DATASET_SCHEMA.names) - set(schema.names)
    if missing:
        raise ValueError(f"{path} is missing schema columns: {sorted(missing)}")
    for name in DATASET_SCHEMA.names:
        if not schema.field(name).type.equals(DATASET_SCHEMA.field(name).type):
            raise ValueError(f"{path} has incompatible type for {name}")


def _distribute(total: int, keys: list[str]) -> dict[str, int]:
    if not keys:
        return {}
    base, remainder = divmod(total, len(keys))
    return {key: base + (1 if index < remainder else 0) for index, key in enumerate(keys)}


def _stratified_sample_indices(
    family_counts: Mapping[str, int],
    sample_budget: int,
    seed: int,
) -> dict[str, set[int]]:
    families = sorted(family_counts)
    quotas = _distribute(sample_budget, families)
    selected: dict[str, set[int]] = {family: set() for family in families}
    for family in families:
        quota = min(quotas[family], family_counts[family])
        if quota:
            rng = random.Random(seed + sum(family.encode("utf-8")))
            selected[family] = set(rng.sample(range(family_counts[family]), quota))
    deficit = sample_budget - sum(len(indices) for indices in selected.values())
    rngs = {
        family: random.Random(seed + sum(family.encode("utf-8")) + 7_919) for family in families
    }
    while deficit > 0:
        progressed = False
        for family in families:
            if deficit == 0:
                break
            if len(selected[family]) >= family_counts[family]:
                continue
            rng = rngs[family]
            for _ in range(family_counts[family] + 1):
                index = rng.randrange(family_counts[family])
                if index not in selected[family]:
                    selected[family].add(index)
                    deficit -= 1
                    progressed = True
                    break
        if not progressed:
            break
    return {family: indices for family, indices in selected.items() if indices}


def _yaml_scalar(value: Any) -> str:
    if isinstance(value, str):
        if value and all(character.isalnum() or character in "-._/" for character in value):
            return value
        return json.dumps(value, ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False)


def _yaml(value: Any, *, level: int = 0) -> list[str]:
    indent = "  " * level
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{indent}{key}:")
                lines.extend(_yaml(item, level=level + 1))
            else:
                lines.append(f"{indent}{key}: {_yaml_scalar(item)}")
        return lines
    if isinstance(value, (list, tuple)):
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f"{indent}-")
                lines.extend(_yaml(item, level=level + 1))
            else:
                lines.append(f"{indent}- {_yaml_scalar(item)}")
        return lines
    return [f"{indent}{_yaml_scalar(value)}"]


def _write_dataset_card(
    dataset_dir: Path,
    *,
    preset: str,
    counts: dict[str, Any],
    rows: int,
    diagram_rows: int,
) -> tuple[Path, Path]:
    metadata = {
        "license": "cc-by-4.0",
        "configs": [
            {
                "config_name": preset,
                "data_files": [
                    {
                        "split": "train",
                        "path": f"data/{preset}/train-*.parquet",
                    },
                    {
                        "split": "test",
                        "path": f"data/{preset}/test-*.parquet",
                    },
                ],
            }
        ],
        "mathfactory": {
            "schema_version": SCHEMA_VERSION,
            "rows": rows,
            "diagram_rows": diagram_rows,
            "counts": counts,
        },
    }
    yaml_lines = _yaml(metadata)
    yaml_path = dataset_dir / "dataset_card.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    readme = (
        "---\n"
        + "\n".join(yaml_lines)
        + "\n---\n\n"
        + f"# {preset}\n\n"
        + "Deterministically generated and independently verified mathematics rows. "
        + "Multimodal rows embed native Hugging Face Image-compatible PNG structs "
        + "and deterministic SVG.\n\n"
        + "## Attribution and Citation\n\n"
        + "Dataset and documentation Copyright 2026 TheRealBillyB, licensed under "
        + "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        + "The `mathfactory` and `mathfactory_rlvr` code is Copyright 2026 "
        + "TheRealBillyB and licensed under "
        + "[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).\n\n"
        + "If you use this dataset, cite: TheRealBillyB (2026), Open Verified "
        + "Math Dataset, CC BY 4.0.\n"
    )
    readme_path = dataset_dir / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    return yaml_path, readme_path


def audit_release(
    dataset_dir: str | Path,
    *,
    rlvr_samples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Audit a generated release directory and write manifest/card artifacts."""

    started = time.perf_counter()
    root = Path(dataset_dir)
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise ValueError(f"no Parquet files found under {root}")
    if rlvr_samples < 1:
        raise ValueError("rlvr_samples must be positive")
    for path in files:
        if path.stat().st_size == 0:
            raise ValueError(f"empty Parquet file: {path}")
        _validate_schema(path)

    train_structures: set[str] = set()
    test_structures: set[str] = set()
    family_counts: Counter[str] = Counter()
    by_branch: dict[str, Counter[str]] = defaultdict(Counter)
    by_difficulty: Counter[str] = Counter()
    by_level: Counter[str] = Counter()
    by_split: Counter[str] = Counter()
    total_rows = 0
    diagram_rows = 0
    family_by_generator: dict[str, str] = {}
    for path in files:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=65_536,
            columns=[
                "structure_hash",
                "split",
                "generator_id",
                "branch_name",
                "difficulty",
                "verification_level",
                "has_diagram",
            ],
        ):
            data = batch.to_pylist()
            for row in data:
                total_rows += 1
                split = str(row["split"])
                structure_hash = str(row["structure_hash"])
                by_split[split] += 1
                by_difficulty[str(row["difficulty"])] += 1
                by_level[str(row["verification_level"])] += 1
                branch = str(row["branch_name"])
                by_branch[branch][split] += 1
                if split == "train":
                    train_structures.add(structure_hash)
                elif split == "test":
                    test_structures.add(structure_hash)
                else:
                    raise ValueError(f"unknown split value: {split}")
                generator_id = str(row["generator_id"])
                if generator_id not in family_by_generator:
                    generator = create_generator(generator_id)
                    family_by_generator[generator_id] = generator.structure_family or generator_id
                family_counts[family_by_generator[generator_id]] += 1
                if row["has_diagram"]:
                    diagram_rows += 1
    overlap = train_structures & test_structures
    if overlap:
        raise AssertionError(
            f"structure_hash leakage across exported rows: {len(overlap)} structures"
        )
    if root.name == "1m_multimodal" and diagram_rows != total_rows:
        raise AssertionError(
            f"multimodal release has {total_rows - diagram_rows} rows without diagrams"
        )
    if root.name != "1m_multimodal" and diagram_rows:
        raise AssertionError("text release unexpectedly contains diagram rows")

    # Deterministic stratified sample, exactly one allocation per family first.
    families = sorted(family_counts)
    sample_budget = min(rlvr_samples, total_rows)
    selected_indices = _stratified_sample_indices(
        family_counts,
        sample_budget,
        seed,
    )
    family_offsets = {family: 0 for family in families}
    sampled_rows: list[tuple[str, dict[str, Any]]] = []
    for path in files:
        parquet = pq.ParquetFile(path)
        columns = [name for name in _AUDIT_COLUMNS if name in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=32_768, columns=columns):
            for row in batch.to_pylist():
                family = family_by_generator[str(row["generator_id"])]
                offset = family_offsets[family]
                family_offsets[family] += 1
                if offset in selected_indices.get(family, set()):
                    sampled_rows.append((family, row))

    from mathfactory_rlvr import verify_answer_details

    rlvr_attempted = 0
    rlvr_passed = 0
    rlvr_by_family: dict[str, dict[str, int]] = {}
    diagram_attempted = 0
    diagram_png_valid = 0
    diagram_svg_valid = 0
    diagram_failures: list[str] = []
    for family, row in sampled_rows:
        result = verify_answer_details(
            row,
            str(row["final_answer"]),
            steps=tuple(row.get("solution_steps") or ()),
        )
        rlvr_attempted += 1
        family_stats = rlvr_by_family.setdefault(
            family,
            {"attempted": 0, "passed": 0},
        )
        family_stats["attempted"] += 1
        if result["passed"] and result["verification_level"] == "L3_STEPS_SYMBOLIC":
            rlvr_passed += 1
            family_stats["passed"] += 1
        if row.get("has_diagram"):
            diagram_attempted += 1
            svg = row.get("diagram_svg")
            png = row.get("diagram_png")
            if isinstance(svg, str):
                try:
                    root_element = ElementTree.fromstring(svg)
                    if root_element.tag.endswith("svg") and "viewBox" in root_element.attrib:
                        diagram_svg_valid += 1
                    else:
                        diagram_failures.append(f"{family}: invalid SVG root")
                except ElementTree.ParseError:
                    diagram_failures.append(f"{family}: malformed SVG")
            else:
                diagram_failures.append(f"{family}: missing SVG")
            if isinstance(png, dict) and isinstance(png.get("bytes"), bytes):
                payload = png["bytes"]
                if payload.startswith(b"\x89PNG\r\n\x1a\n"):
                    try:
                        Image.open(io.BytesIO(payload)).verify()
                        diagram_png_valid += 1
                    except Exception:
                        diagram_failures.append(f"{family}: invalid PNG data")
                else:
                    diagram_failures.append(f"{family}: invalid PNG header")
            else:
                diagram_failures.append(f"{family}: missing PNG")
        elif row.get("diagram_svg") is not None or row.get("diagram_png") is not None:
            diagram_failures.append(f"{family}: text row carries a diagram payload")
    if diagram_failures:
        raise AssertionError("; ".join(diagram_failures[:10]))

    counts = {
        "by_split": dict(sorted(by_split.items())),
        "by_branch": {
            branch: dict(sorted(split_counts.items()))
            for branch, split_counts in sorted(by_branch.items())
        },
        "by_difficulty": dict(sorted(by_difficulty.items(), key=lambda item: int(item[0]))),
        "by_verification_level": dict(sorted(by_level.items())),
        "by_family": dict(sorted(family_counts.items())),
    }
    yaml_path, readme_path = _write_dataset_card(
        root,
        preset=root.name,
        counts=counts,
        rows=total_rows,
        diagram_rows=diagram_rows,
    )
    elapsed = time.perf_counter() - started
    manifest = {
        "manifest_version": "1.0",
        "created_at": utc_timestamp(),
        "preset": root.name,
        "schema_version": SCHEMA_VERSION,
        "license": "cc-by-4.0",
        "code_license": "Apache-2.0",
        "rows": total_rows,
        "files": [path.as_posix() for path in files],
        "file_count": len(files),
        "split_isolation": {
            "train_structures": len(train_structures),
            "test_structures": len(test_structures),
            "overlap": 0,
        },
        "counts": counts,
        "rlvr": {
            "samples": rlvr_attempted,
            "passed": rlvr_passed,
            "pass_rate": rlvr_passed / rlvr_attempted if rlvr_attempted else 0.0,
            "by_family": dict(sorted(rlvr_by_family.items())),
        },
        "diagrams": {
            "rows": diagram_rows,
            "sampled": diagram_attempted,
            "valid_png": diagram_png_valid,
            "valid_svg": diagram_svg_valid,
        },
        "audit_seconds": elapsed,
        "dataset_card": {
            "yaml": yaml_path.as_posix(),
            "readme": readme_path.as_posix(),
        },
        "passed": rlvr_passed == rlvr_attempted and not diagram_failures,
    }
    manifest_path = root / "release_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


__all__ = ["audit_release"]
