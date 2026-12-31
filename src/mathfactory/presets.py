"""Chunked Hugging Face release presets with resumable shared deduplication."""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .diagrams import supports_diagram
from .pipeline import GenerationConfig, default_worker_count, run_generation
from .registry import create_generator, generator_ids
from .seeding import derive_seed, rng_for

PRESET_TARGETS = {
    "1m_text": 1_000_000,
    "1m_multimodal": 1_000_000,
    "10m": 10_000_000,
    "50m": 50_000_000,
}
MULTIMODAL_PRESETS = frozenset({"1m_multimodal"})


@dataclass(frozen=True, slots=True)
class PresetRunResult:
    preset: str
    run_id: str
    root: Path
    data_dir: Path
    manifest_path: Path
    files: tuple[Path, ...]
    rows: int
    attempted: int
    diagrams: int
    seconds: float
    resumed: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["root"] = self.root.as_posix()
        payload["data_dir"] = self.data_dir.as_posix()
        payload["manifest_path"] = self.manifest_path.as_posix()
        payload["files"] = [path.as_posix() for path in self.files]
        payload["rows_per_second"] = self.rows / self.seconds if self.seconds else 0.0
        payload["diagrams_per_second"] = self.diagrams / self.seconds if self.seconds else 0.0
        return payload


@lru_cache(maxsize=1)
def _family_map() -> dict[str, str]:
    mapping = {}
    for generator_id in generator_ids():
        generator = create_generator(generator_id)
        mapping[generator_id] = generator.structure_family or generator_id
    return mapping


@lru_cache(maxsize=1)
def diagram_generator_ids() -> tuple[str, ...]:
    """Return variants whose generated specs have deterministic diagrams."""

    supported = []
    for generator_id in generator_ids():
        generator = create_generator(generator_id)
        seed = derive_seed(0, "diagram-support", generator_id)
        problem = generator.generate(rng_for(seed), 1)
        if problem.problem_spec is not None and supports_diagram(problem.problem_spec):
            supported.append(generator_id)
    return tuple(supported)


def _distribute(total: int, items: Sequence[str]) -> dict[str, int]:
    if total < 0:
        raise ValueError("target rows cannot be negative")
    if not items:
        return {}
    base, remainder = divmod(total, len(items))
    return {item: base + (1 if index < remainder else 0) for index, item in enumerate(items)}


def allocate_preset_attempts(
    target_rows: int,
    variants: Sequence[str] | None = None,
    *,
    family_by_generator: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Allocate attempts evenly across structure families and their variants."""

    selected = tuple(sorted(variants or generator_ids()))
    families = family_by_generator or _family_map()
    grouped: dict[str, list[str]] = defaultdict(list)
    for generator_id in selected:
        grouped[families[generator_id]].append(generator_id)
    family_quotas = _distribute(target_rows, sorted(grouped))
    allocation: dict[str, int] = {}
    for family in sorted(grouped):
        allocation.update(_distribute(family_quotas[family], sorted(grouped[family])))
    return {generator_id: count for generator_id, count in sorted(allocation.items()) if count > 0}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object at {path}")
    return value


def _manifest_stats(manifests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    totals = {
        "attempted": 0,
        "verified": 0,
        "written": 0,
        "unique_structures": 0,
        "rejections": Counter(),
        "verification_levels": Counter(),
        "rows_by_branch": Counter(),
        "difficulty_histogram": Counter(),
    }
    for manifest in manifests:
        stats = manifest.get("stats", {})
        for key in ("attempted", "verified", "written", "unique_structures"):
            totals[key] += int(stats.get(key, 0))
        for key in ("rejections", "verification_levels", "rows_by_branch"):
            totals[key].update(stats.get(key, {}))
        totals["difficulty_histogram"].update(stats.get("difficulty_histogram", {}))
    return {
        **{key: value for key, value in totals.items() if not isinstance(value, Counter)},
        "rejections": dict(sorted(totals["rejections"].items())),
        "verification_levels": dict(sorted(totals["verification_levels"].items())),
        "rows_by_branch": dict(sorted(totals["rows_by_branch"].items())),
        "difficulty_histogram": dict(sorted(totals["difficulty_histogram"].items())),
    }


def _assemble_release(
    *,
    source_files: Sequence[Path],
    data_dir: Path,
    run_id: str,
    rows_per_shard: int,
) -> tuple[list[Path], dict[str, int], int]:
    """Split mixed-source shards into native train/test release shards."""

    data_dir.mkdir(parents=True, exist_ok=True)
    temporary = data_dir.parent / f".{data_dir.name}-assembly-{run_id}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    writers: dict[str, pq.ParquetWriter] = {}
    temporary_files: dict[str, list[Path]] = {"train": [], "test": []}
    shard_rows = {"train": 0, "test": 0}
    counts = {"train": 0, "test": 0}
    diagram_rows = 0
    schema: pa.Schema | None = None
    try:
        for source in source_files:
            parquet = pq.ParquetFile(source)
            if schema is None:
                schema = parquet.schema_arrow
            for batch in parquet.iter_batches(batch_size=65_536):
                table = pa.Table.from_batches([batch], schema=parquet.schema_arrow)
                for split in ("train", "test"):
                    mask = pa.array(
                        [value == split for value in table.column("split").to_pylist()],
                        type=pa.bool_(),
                    )
                    selected = table.filter(mask)
                    if selected.num_rows == 0:
                        continue
                    diagram_rows += sum(
                        1 for value in selected.column("has_diagram").to_pylist() if value
                    )
                    counts[split] += selected.num_rows
                    if split not in writers:
                        path = temporary / f"{split}-{len(temporary_files[split]):05d}.tmp"
                        temporary_files[split].append(path)
                        writers[split] = pq.ParquetWriter(
                            path,
                            schema,
                            compression="zstd",
                            compression_level=9,
                        )
                    writer = writers[split]
                    # Rotate shards to keep each file bounded.
                    if (
                        shard_rows[split] > 0
                        and shard_rows[split] + selected.num_rows > rows_per_shard
                    ):
                        writer.close()
                        path = temporary / f"{split}-{len(temporary_files[split]):05d}.tmp"
                        temporary_files[split].append(path)
                        writers[split] = pq.ParquetWriter(
                            path,
                            schema,
                            compression="zstd",
                            compression_level=9,
                        )
                        writer = writers[split]
                        shard_rows[split] = 0
                    writer.write_table(selected)
                    shard_rows[split] += selected.num_rows
    finally:
        for writer in writers.values():
            writer.close()

    final_files: list[Path] = []
    for split in ("train", "test"):
        shard_count = len(temporary_files[split])
        for index, source in enumerate(temporary_files[split]):
            destination = data_dir / (f"{split}-{index:05d}-of-{shard_count:05d}.parquet")
            if destination.exists():
                destination.unlink()
            source.replace(destination)
            final_files.append(destination)
    keep = set(final_files)
    for pattern in ("train-*-of-*.parquet", "test-*-of-*.parquet"):
        for stale in data_dir.glob(pattern):
            if stale not in keep:
                stale.unlink()
    shutil.rmtree(temporary)
    return sorted(final_files), counts, diagram_rows


def run_preset(
    preset: str,
    *,
    output_dir: str | Path,
    target_rows: int | None = None,
    chunk_size: int = 500_000,
    run_id: str | None = None,
    master_seed: int = 0,
    workers: int | None = None,
) -> PresetRunResult:
    """Generate a preset in resumable chunks against one shared SQLite file."""

    if preset not in PRESET_TARGETS:
        raise ValueError(f"unknown preset: {preset}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    target = PRESET_TARGETS[preset] if target_rows is None else int(target_rows)
    if target < 1:
        raise ValueError("target_rows must be positive")
    multimodal = preset in MULTIMODAL_PRESETS
    selected = diagram_generator_ids() if multimodal else generator_ids()
    if not selected:
        raise ValueError("preset has no eligible generators")

    root = Path(output_dir)
    data_dir = root / "data" / preset
    manifest_dir = root / "manifests" / preset
    work_dir = root / "work" / preset
    manifest_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    actual_run_id = run_id or f"{preset}-release"
    plan_path = manifest_dir / f"{actual_run_id}-plan.json"
    plan = {
        "preset": preset,
        "run_id": actual_run_id,
        "target_rows": target,
        "chunk_size": chunk_size,
        "master_seed": master_seed,
        "multimodal": multimodal,
        "generator_ids": list(selected),
    }
    if plan_path.exists():
        saved_plan = _read_json(plan_path)
        for key, value in plan.items():
            if saved_plan.get(key) != value:
                raise ValueError(f"run_id {actual_run_id} already exists with a different {key}")
    else:
        plan_path.write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    dedup_path = root / f"{preset}.dedup.sqlite"
    started = time.perf_counter()
    chunk_manifests: list[dict[str, Any]] = []
    attempted = 0
    written = 0
    saturated: set[str] = set()
    max_chunks = max(1, (target + chunk_size - 1) // chunk_size) * 4
    resumed = False

    for chunk_index in range(max_chunks):
        if written >= target:
            break
        active = [generator_id for generator_id in selected if generator_id not in saturated]
        if not active:
            break
        remaining = target - written
        chunk_target = min(chunk_size, remaining)
        allocation = allocate_preset_attempts(chunk_target, active)
        if not allocation:
            break
        chunk_run_id = f"{actual_run_id}-chunk-{chunk_index:05d}"
        chunk_manifest_path = manifest_dir / f"{chunk_run_id}.json"
        if chunk_manifest_path.exists():
            manifest = _read_json(chunk_manifest_path)
            resumed = True
        else:
            chunk_config = GenerationConfig(
                master_seed=master_seed + chunk_index,
                count_per_generator=0,
                generator_ids=tuple(sorted(allocation)),
                workers=workers or default_worker_count(),
                output_dir=work_dir,
                manifest_dir=manifest_dir,
                dedup_backend="sqlite",
                dedup_path=dedup_path,
                rows_per_shard=max(chunk_size, 1),
                task_batch_size=max(1, min(chunk_size, 10_000)),
                include_diagrams=multimodal,
            )
            # ``count_per_generator`` is a single value, so split allocations by
            # issuing one run per distinct attempt count within the chunk.
            manifest = _run_allocated_chunk(
                chunk_config,
                chunk_run_id,
                allocation,
            )
        chunk_manifests.append(manifest)
        stats = manifest.get("stats", {})
        attempted += int(stats.get("attempted", 0))
        written += int(stats.get("written", 0))
        resumed = resumed or bool(manifest.get("dedup", {}).get("resumed", False))
        for generator_id, data in (manifest.get("saturation") or {}).items():
            if data.get("saturated"):
                saturated.add(generator_id)

    # Load any completed chunk manifests on a resumed run that finished in a
    # previous process but did not reach assembly.
    known_paths = {
        Path(output["path"])
        for manifest in chunk_manifests
        for output in manifest.get("outputs", [])
    }
    for path in sorted(manifest_dir.glob(f"{actual_run_id}-chunk-*.json")):
        if "-part-" in path.name:
            continue
        manifest = _read_json(path)
        if manifest in chunk_manifests:
            continue
        chunk_manifests.append(manifest)
        for output in manifest.get("outputs", []):
            known_paths.add(Path(output["path"]))
        stats = manifest.get("stats", {})
        attempted += int(stats.get("attempted", 0))
        written += int(stats.get("written", 0))
        for generator_id, data in (manifest.get("saturation") or {}).items():
            if data.get("saturated"):
                saturated.add(generator_id)
    source_files = sorted(path for path in known_paths if path.exists())
    files, counts, diagram_rows = _assemble_release(
        source_files=source_files,
        data_dir=data_dir,
        run_id=actual_run_id,
        rows_per_shard=chunk_size,
    )
    elapsed = time.perf_counter() - started
    aggregate = _manifest_stats(chunk_manifests)
    preset_manifest = {
        "preset": preset,
        "run_id": actual_run_id,
        "target_rows": target,
        "multimodal": multimodal,
        "chunk_size": chunk_size,
        "chunks": len(chunk_manifests),
        "resumed": resumed,
        "dedup_path": dedup_path.as_posix(),
        "stats": aggregate,
        "release": {
            "rows": counts["train"] + counts["test"],
            "train_rows": counts["train"],
            "test_rows": counts["test"],
            "diagram_rows": diagram_rows,
            "files": [path.as_posix() for path in files],
        },
        "throughput": {
            "seconds": elapsed,
            "rows_per_second": (counts["train"] + counts["test"]) / elapsed if elapsed else 0.0,
            "diagrams_per_second": diagram_rows / elapsed if elapsed else 0.0,
        },
    }
    manifest_path = manifest_dir / f"{actual_run_id}-preset.json"
    manifest_path.write_text(
        json.dumps(preset_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return PresetRunResult(
        preset=preset,
        run_id=actual_run_id,
        root=root,
        data_dir=data_dir,
        manifest_path=manifest_path,
        files=tuple(files),
        rows=counts["train"] + counts["test"],
        attempted=attempted,
        diagrams=diagram_rows,
        seconds=elapsed,
        resumed=resumed,
    )


def _run_allocated_chunk(
    config: GenerationConfig,
    run_id: str,
    allocation: Mapping[str, int],
) -> dict[str, Any]:
    """Run one chunk, honoring per-variant attempt allocations.

    ``run_generation`` accepts one count per invocation, so allocations with
    different counts are handled as separate sub-runs sharing one SQLite
    database and one parent chunk manifest. In practice allocations differ by
    at most one between variants, so this is at most two runs.
    """

    by_count: dict[int, list[str]] = defaultdict(list)
    for generator_id, count in allocation.items():
        by_count[count].append(generator_id)
    manifests = []
    outputs: list[dict[str, Any]] = []
    aggregate_stats = {
        "attempted": 0,
        "verified": 0,
        "written": 0,
        "unique_structures": 0,
        "rejections": Counter(),
        "verification_levels": Counter(),
        "rows_by_branch": Counter(),
        "difficulty_histogram": Counter(),
    }
    saturation: dict[str, Any] = {}
    resumed = False
    for index, (count, generator_group) in enumerate(sorted(by_count.items())):
        sub_run_id = run_id if len(by_count) == 1 else f"{run_id}-part-{index}"
        sub_manifest_path = config.manifest_dir / f"{sub_run_id}.json"
        if sub_manifest_path.exists():
            manifest = _read_json(sub_manifest_path)
        else:
            sub_config = GenerationConfig(
                master_seed=config.master_seed,
                count_per_generator=count,
                generator_ids=tuple(sorted(generator_group)),
                workers=config.workers,
                output_dir=config.output_dir,
                manifest_dir=config.manifest_dir,
                dedup_backend=config.dedup_backend,
                dedup_path=config.dedup_path,
                rows_per_shard=config.rows_per_shard,
                task_batch_size=config.task_batch_size,
                include_diagrams=config.include_diagrams,
            )
            run = run_generation(sub_config, run_id=sub_run_id)
            manifest = run.manifest
        manifests.append(manifest)
        outputs.extend(manifest.get("outputs", []))
        resumed = resumed or bool(manifest.get("dedup", {}).get("resumed"))
        stats = manifest.get("stats", {})
        for key in ("attempted", "verified", "written", "unique_structures"):
            aggregate_stats[key] += int(stats.get(key, 0))
        for key in ("rejections", "verification_levels", "rows_by_branch"):
            aggregate_stats[key].update(stats.get(key, {}))
        aggregate_stats["difficulty_histogram"].update(stats.get("difficulty_histogram", {}))
        saturation.update(manifest.get("saturation") or {})
    stats_payload = {
        **{key: value for key, value in aggregate_stats.items() if not isinstance(value, Counter)},
        "rejections": dict(sorted(aggregate_stats["rejections"].items())),
        "verification_levels": dict(sorted(aggregate_stats["verification_levels"].items())),
        "rows_by_branch": dict(sorted(aggregate_stats["rows_by_branch"].items())),
        "difficulty_histogram": dict(sorted(aggregate_stats["difficulty_histogram"].items())),
    }
    manifest = {
        "manifest_version": "1.0",
        "run_id": run_id,
        "stats": stats_payload,
        "outputs": outputs,
        "saturation": saturation,
        "dedup": {"resumed": resumed},
    }
    path = config.manifest_dir / f"{run_id}.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


__all__ = [
    "MULTIMODAL_PRESETS",
    "PRESET_TARGETS",
    "PresetRunResult",
    "allocate_preset_attempts",
    "diagram_generator_ids",
    "run_preset",
]
