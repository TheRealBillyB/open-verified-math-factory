from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mathfactory.metrics import RunStats
from mathfactory.pipeline import GenerationConfig, run_generation


def test_run_stats_snapshot_is_compact() -> None:
    stats = RunStats()
    for index in range(10_000):
        stats.record_attempt()
        stats.record_verified(is_new=index % 2 == 0)

    snapshot = stats.to_snapshot()
    assert "structure_attempts" not in snapshot
    assert "seen_structures" not in snapshot
    assert len(json.dumps(snapshot)) < 1_000

    restored = RunStats.from_snapshot(snapshot)
    assert restored.attempted == 10_000
    assert restored.verified == 10_000
    assert restored.unique_structures == 5_000


def test_sqlite_batch_snapshots_stay_compact(tmp_path: Path) -> None:
    database = tmp_path / "dedup.sqlite"
    run = run_generation(
        GenerationConfig(
            master_seed=1,
            count_per_generator=2_000,
            generator_ids=("msc05_combinations_v1",),
            workers=1,
            dedup_backend="sqlite",
            dedup_path=database,
            output_dir=tmp_path / "output",
            manifest_dir=tmp_path / "audits",
            task_batch_size=50,
            rows_per_shard=50,
        ),
        run_id="compact-stats",
    )
    assert run.stats.attempted == 2_000

    second_run = run_generation(
        GenerationConfig(
            master_seed=1,
            count_per_generator=2_000,
            generator_ids=("msc05_combinations_v1",),
            workers=1,
            dedup_backend="sqlite",
            dedup_path=database,
            output_dir=tmp_path / "output",
            manifest_dir=tmp_path / "audits",
            task_batch_size=50,
            rows_per_shard=50,
        ),
        run_id="compact-stats-2",
    )
    assert second_run.stats.attempted == 2_000
    assert second_run.stats.unique_structures == run.stats.unique_structures

    connection = sqlite3.connect(database)
    try:
        lengths = [
            int(row[0])
            for row in connection.execute(
                "SELECT length(stats_json) FROM batches WHERE run_id = ?",
                ("compact-stats",),
            ).fetchall()
        ]
    finally:
        connection.close()
    assert lengths
    assert max(lengths) < 2_048
    assert max(lengths) - min(lengths) < 1_024
