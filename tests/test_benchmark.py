from __future__ import annotations

from pathlib import Path

from mathfactory.benchmark import run_dedup_benchmark


def test_dedup_benchmark_backends_are_equivalent(tmp_path: Path) -> None:
    result = run_dedup_benchmark(
        count=5_000,
        batch_size=250,
        workdir=tmp_path,
    )
    assert result["equivalent"]
    assert result["candidates"] == 5_000
    assert result["structure_count"] > 0
    assert result["memory_rejections"] == result["sqlite_rejections"]
    assert result["row_order_sha256"]
    assert result["parquet_rows"] == result["accepted"]
    assert result["recovery_probe"]["recovered"]
