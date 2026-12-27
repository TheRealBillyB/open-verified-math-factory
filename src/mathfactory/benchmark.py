"""Deterministic equivalence and performance benchmark for dedup backends."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .dedup import DedupGate, SplitAssigner, make_structure_hash
from .dedup_sqlite import SQLiteDedupGate


def _decision_text(decision: Any) -> str:
    return f"{int(decision.accepted)}|{decision.reason}|{decision.split}\n"


def run_dedup_benchmark(
    *,
    count: int = 1_000_000,
    batch_size: int = 1_000,
    workdir: str | Path,
    keep_database: bool = False,
) -> dict[str, Any]:
    if count < 1:
        raise ValueError("count must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    database_path = workdir / "dedup-benchmark.sqlite"
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{database_path}{suffix}")
        if candidate.exists():
            candidate.unlink()

    split_assigner = SplitAssigner(test_fraction=0.05, seed=0)
    memory = DedupGate(framing_cap=5, split_assigner=split_assigner)
    sqlite = SQLiteDedupGate(
        database_path,
        framing_cap=5,
        split_assigner=split_assigner,
    )

    family_count = 150_000
    families = [
        make_structure_hash("benchmark", f"family:{family}") for family in range(family_count)
    ]
    framing_types = (
        "symbolic",
        "word_problem",
        "inverse",
        "error_detection",
        "proof",
    )

    memory_seconds = 0.0
    sqlite_seconds = 0.0
    accepted = 0
    memory_rejections: Counter[str] = Counter()
    sqlite_rejections: Counter[str] = Counter()
    digest = hashlib.sha256()

    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        memory.begin_batch()
        sqlite.begin_batch()
        for index in range(start, stop):
            source_index = index - 1 if index > 0 and index % 997 == 0 else index
            family = source_index % family_count
            variant = source_index // family_count
            text = (
                f"Solve problem family {family} variant {variant} with coefficient {source_index}"
            )
            structure = families[family]
            framing = framing_types[variant % len(framing_types)]

            started = time.perf_counter()
            memory_decision = memory.check_and_add(
                problem_text=text,
                structure_hash=structure,
                framing_type=framing,
            )
            memory_seconds += time.perf_counter() - started

            started = time.perf_counter()
            sqlite_decision = sqlite.check_and_add(
                problem_text=text,
                structure_hash=structure,
                framing_type=framing,
            )
            sqlite_seconds += time.perf_counter() - started

            if sqlite_decision != memory_decision:
                raise AssertionError(
                    f"backend mismatch at candidate {index}: {memory_decision} != {sqlite_decision}"
                )
            digest.update(_decision_text(memory_decision).encode())
            accepted += int(memory_decision.accepted)
            if not memory_decision.accepted:
                memory_rejections[memory_decision.reason] += 1
                sqlite_rejections[sqlite_decision.reason] += 1
        memory.commit_batch()
        started = time.perf_counter()
        sqlite.commit_batch()
        sqlite_seconds += time.perf_counter() - started

    sqlite_count = sqlite.structure_count()
    sqlite.close()
    database_bytes = database_path.stat().st_size

    if memory.structure_count() != sqlite_count:
        raise AssertionError("structure counts differ between backends")
    if memory_rejections != sqlite_rejections:
        raise AssertionError("rejection counts differ between backends")

    result = {
        "candidates": count,
        "batch_size": batch_size,
        "family_count": family_count,
        "accepted": accepted,
        "memory_seconds": round(memory_seconds, 6),
        "sqlite_seconds": round(sqlite_seconds, 6),
        "memory_rejections": dict(sorted(memory_rejections.items())),
        "sqlite_rejections": dict(sorted(sqlite_rejections.items())),
        "decision_stream_sha256": digest.hexdigest(),
        "structure_count": sqlite_count,
        "sqlite_database_bytes": database_bytes,
        "equivalent": True,
    }

    if not keep_database:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()
    return result


def write_benchmark_result(result: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination
