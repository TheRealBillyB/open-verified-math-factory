from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mathfactory.presets import (
    allocate_preset_attempts,
    diagram_generator_ids,
    run_preset,
)
from mathfactory.registry import create_generator, generator_ids
from mathfactory.release_audit import audit_release


def test_diagram_supported_variants_are_stable() -> None:
    supported = diagram_generator_ids()
    assert len(supported) == 48
    assert "msc51_triangle_area_v1" in supported
    assert "msc76_channel_flow_profile_inverse_v1" in supported
    assert "msc80_composite_conduction_inverse_v1" in supported
    assert "msc05_combinations_v1" not in supported


def test_balanced_allocation_covers_every_variant() -> None:
    allocation = allocate_preset_attempts(3500)
    assert sum(allocation.values()) == 3500
    assert set(allocation) == set(generator_ids())
    families: dict[str, list[int]] = {}
    for generator_id, count in allocation.items():
        family = create_generator(generator_id).structure_family
        families.setdefault(family, []).append(count)
    for counts in families.values():
        assert max(counts) - min(counts) <= 1


def test_preset_text_dry_run_and_release_audit(tmp_path: Path) -> None:
    run = run_preset(
        "1m_text",
        output_dir=tmp_path,
        target_rows=3500,
        chunk_size=500_000,
        workers=1,
    )
    assert run.rows == 3500
    assert run.attempted >= 3500
    assert run.diagrams == 0
    assert len(run.files) >= 2
    assert all(path.exists() and path.stat().st_size > 0 for path in run.files)

    first_file = run.files[0]
    schema = pq.ParquetFile(first_file).schema_arrow
    assert "has_diagram" in schema.names
    assert "diagram_svg" in schema.names
    assert pa.types.is_struct(schema.field("diagram_png").type)
    huggingface = json.loads(schema.metadata[b"huggingface"])
    assert huggingface["info"]["features"]["diagram_png"]["_type"] == "Image"
    rows = pq.read_table(first_file).to_pylist()
    assert all(row["has_diagram"] is False for row in rows)
    assert all(row["diagram_svg"] is None for row in rows)
    assert all(row["diagram_png"] is None for row in rows)

    manifest = audit_release(run.data_dir, rlvr_samples=100)
    assert manifest["passed"]
    assert manifest["rows"] == 3500
    assert manifest["split_isolation"]["overlap"] == 0
    assert manifest["rlvr"]["pass_rate"] == 1.0
    assert manifest["rlvr"]["samples"] == 100
    assert manifest["diagrams"] == {
        "rows": 0,
        "sampled": 0,
        "valid_png": 0,
        "valid_svg": 0,
    }
    assert (run.data_dir / "release_manifest.json").exists()
    assert (run.data_dir / "dataset_card.yaml").exists()
    readme = (run.data_dir / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\nlicense: cc-by-4.0")
    assert "by_verification_level" in readme
    assert "license: cc-by-4.0" in readme
    assert "TheRealBillyB" in readme
    assert "Apache-2.0" in readme
    assert "CC BY 4.0" in readme
    card_yaml = (run.data_dir / "dataset_card.yaml").read_text(encoding="utf-8")
    assert "license: cc-by-4.0" in card_yaml


def test_multimodal_preset_embeds_native_image_struct(tmp_path: Path) -> None:
    run = run_preset(
        "1m_multimodal",
        output_dir=tmp_path,
        target_rows=200,
        chunk_size=100,
        workers=1,
    )
    assert run.rows == 200
    assert run.diagrams == 200
    manifest = audit_release(run.data_dir, rlvr_samples=100)
    assert manifest["passed"]
    assert manifest["diagrams"]["valid_png"] == 100
    assert manifest["diagrams"]["valid_svg"] == 100
    assert manifest["rlvr"]["pass_rate"] == 1.0

    table = pq.read_table(run.files[0])
    row = next(row for row in table.to_pylist() if row["has_diagram"])
    assert row["diagram_svg"].startswith("<svg")
    assert row["diagram_png"]["bytes"].startswith(b"\x89PNG\r\n\x1a\n")
    assert row["diagram_png"]["path"] is None


def test_preset_resume_uses_shared_sqlite_without_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mathfactory.presets as presets

    selected = (
        "msc05_combinations_v1",
        "msc15_linear_system_v1",
        "msc26_polynomial_derivative_v1",
    )
    monkeypatch.setattr(presets, "generator_ids", lambda: selected)
    original = presets._run_allocated_chunk
    calls = {"count": 0}

    def crash_on_second_chunk(config, run_id, allocation):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("simulated crash")
        return original(config, run_id, allocation)

    monkeypatch.setattr(presets, "_run_allocated_chunk", crash_on_second_chunk)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_preset(
            "1m_text",
            output_dir=tmp_path,
            target_rows=12,
            chunk_size=4,
            run_id="resume-test",
            workers=1,
        )
    monkeypatch.setattr(presets, "_run_allocated_chunk", original)

    resumed = run_preset(
        "1m_text",
        output_dir=tmp_path,
        target_rows=12,
        chunk_size=4,
        run_id="resume-test",
        workers=1,
    )
    assert resumed.rows == 12
    assert resumed.resumed
    assert (tmp_path / "1m_text.dedup.sqlite").exists()
    manifest = json.loads(resumed.manifest_path.read_text(encoding="utf-8"))
    assert manifest["resumed"]
    assert manifest["chunks"] == 3
    assert manifest["release"]["rows"] == 12
