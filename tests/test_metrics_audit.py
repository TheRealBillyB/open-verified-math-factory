from __future__ import annotations

from pathlib import Path

from mathfactory.audit import load_manifests, write_manifest
from mathfactory.metrics import RunStats, SaturationTracker, aggregate_manifests


def test_saturation_tracker_requires_two_low_windows() -> None:
    tracker = SaturationTracker(window_size=10, threshold=0.15)
    for index in range(9):
        assert tracker.add(f"unique-{index}") is None
    first = tracker.add("unique-9")
    assert first is not None
    assert first.unique_structure_rate == 1.0
    assert not tracker.saturated

    for _ in range(2):
        for _ in range(10):
            tracker.add("seen-0")
    assert tracker.low_windows == 2
    assert tracker.saturated


def test_run_stats_rates_and_manifest_aggregation(tmp_path: Path) -> None:
    stats = RunStats()
    stats.record_attempt()
    stats.record_attempt()
    stats.record_verified(structure_hash="a")
    stats.record_rejection("verification_failed")
    stats.record_written(
        branch_name="calculus",
        difficulty=3,
        verification_level="L3_STEPS_SYMBOLIC",
    )
    assert stats.verification_yield == 0.5
    assert stats.unique_structure_rate == 1.0

    manifest = {"stats": stats.to_dict()}
    path = write_manifest(tmp_path / "run.json", manifest)
    assert load_manifests(tmp_path) == [manifest]
    summary = aggregate_manifests([manifest])
    assert summary["attempted"] == 2
    assert summary["written"] == 1
    assert summary["rejections"] == {"verification_failed": 1}
    assert path.exists()
