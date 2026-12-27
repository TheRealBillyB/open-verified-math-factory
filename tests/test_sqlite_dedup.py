from __future__ import annotations

from pathlib import Path

from mathfactory.dedup import (
    DedupGate,
    SplitAssigner,
    exact_problem_hash,
    make_structure_hash,
)
from mathfactory.dedup_sqlite import (
    SQLiteDedupGate,
    _fingerprint_from_blob,
    _fingerprint_to_blob,
)


def _candidate(index: int) -> tuple[str, str, str]:
    family = index % 400
    structure = make_structure_hash("benchmark", f"family:{family}")
    text = f"Solve variant {index} for family {family} with values {index * 7}"
    framing = ("symbolic", "word_problem", "inverse", "error_detection", "proof")[index % 5]
    return text, structure, framing


def test_sqlite_dedup_matches_memory_and_uses_blob_fingerprints(tmp_path: Path) -> None:
    split_assigner = SplitAssigner(test_fraction=0.05, seed=0)
    memory = DedupGate(framing_cap=5, split_assigner=split_assigner)
    sqlite = SQLiteDedupGate(
        tmp_path / "dedup.sqlite",
        framing_cap=5,
        split_assigner=split_assigner,
    )

    accepted = 0
    count = 2_000
    batch_size = 100
    for start in range(0, count, batch_size):
        sqlite.begin_batch()
        for index in range(start, min(start + batch_size, count)):
            text, structure, framing = _candidate(index)
            memory_decision = memory.check_and_add(
                problem_text=text,
                structure_hash=structure,
                framing_type=framing,
            )
            sqlite_decision = sqlite.check_and_add(
                problem_text=text,
                structure_hash=structure,
                framing_type=framing,
            )
            assert sqlite_decision == memory_decision
            accepted += int(memory_decision.accepted)
        sqlite.commit_batch()
    sqlite.close()

    assert accepted > 0

    import sqlite3

    with sqlite3.connect(tmp_path / "dedup.sqlite") as connection:
        storage_type, length = connection.execute(
            "SELECT typeof(fingerprint), length(fingerprint) FROM structure_fingerprints LIMIT 1"
        ).fetchone()
        assert storage_type == "blob"
        assert length == 8
        assert connection.execute("SELECT COUNT(*) FROM structures").fetchone()[0] == (
            memory.structure_count()
        )


def test_sqlite_fingerprint_full_unsigned_range_round_trip() -> None:
    for value in (0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1):
        assert _fingerprint_from_blob(_fingerprint_to_blob(value)) == value


def test_sqlite_batch_rollback_restores_state(tmp_path: Path) -> None:
    gate = SQLiteDedupGate(tmp_path / "rollback.sqlite")
    text, structure, framing = _candidate(0)

    gate.begin_batch()
    first = gate.check_and_add(
        problem_text=text,
        structure_hash=structure,
        framing_type=framing,
    )
    assert first.accepted
    gate.rollback_batch()

    gate.begin_batch()
    second = gate.check_and_add(
        problem_text=text,
        structure_hash=structure,
        framing_type=framing,
    )
    assert second.accepted
    gate.commit_batch()
    assert gate.structure_count() == 1
    gate.close()


def test_exact_hash_blob_helper_matches_in_memory_hash() -> None:
    text = "Compute 2 + 2."
    assert exact_problem_hash(text) == exact_problem_hash("  Compute   2 + 2. ")
