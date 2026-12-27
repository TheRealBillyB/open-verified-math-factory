"""Deterministic equivalence and performance benchmark for dedup backends."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .dedup import DedupGate, SplitAssigner, make_structure_hash
from .dedup_sqlite import (
    SQLiteDedupGate,
    cleanup_orphan_temporary_shards,
    recover_committed_shards,
)
from .models import (
    GeneratedProblem,
    RawProblem,
    VerificationLevel,
    VerificationResult,
)
from .pipeline import GenerationConfig, run_generation
from .storage import (
    VerifiedParquetWriter,
    read_parquet_rows,
)
from .verification import (
    candidate_answer_sha256,
    problem_fingerprint,
    steps_fingerprint,
)


def _decision_text(decision: Any) -> str:
    return f"{int(decision.accepted)}|{decision.reason}|{decision.split}\n"


def _benchmark_record(
    *,
    source_index: int,
    text: str,
    structure_hash: str,
    framing: str,
) -> tuple[GeneratedProblem, VerificationResult]:
    final_answer = str(source_index)
    problem = RawProblem(
        problem=text,
        final_answer=final_answer,
        answer_format="exact_int",
        msc_codes=("00",),
        msc_primary="00",
        branch_name="benchmark",
        difficulty=1,
        framing_type=framing,
        structure_key=structure_hash,
        structure_family="benchmark",
    )
    generated = GeneratedProblem(
        problem=problem,
        generator_id="benchmark_generator",
        verifier_id="benchmark_verifier",
        seed=source_index,
        structure_hash=structure_hash,
    )
    verification = VerificationResult(
        passed=True,
        verifier_id="benchmark_verifier",
        verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
        candidate_answer_sha256=candidate_answer_sha256(final_answer),
        problem_sha256=problem_fingerprint(text),
        steps_sha256=steps_fingerprint(()),
    )
    return generated, verification


def _write_accepted_record(
    writer: VerifiedParquetWriter,
    *,
    source_index: int,
    text: str,
    structure_hash: str,
    framing: str,
    split: str,
) -> None:
    generated, verification = _benchmark_record(
        source_index=source_index,
        text=text,
        structure_hash=structure_hash,
        framing=framing,
    )
    writer.write(generated, verification, split=split)


def _row_order_digest(paths: list[Path]) -> tuple[str, int]:
    digest = hashlib.sha256()
    row_count = 0
    for path in paths:
        for row in read_parquet_rows(path):
            digest.update(f"{row['id']}|{row['structure_hash']}|{row['split']}\n".encode())
            row_count += 1
    return digest.hexdigest(), row_count


def run_recovery_probe(workdir: str | Path) -> dict[str, Any]:
    """Simulate a crash after SQLite commit but before shard publication."""

    root = Path(workdir) / "recovery-probe"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    database = root / "dedup.sqlite"
    output = root / "output"

    gate = SQLiteDedupGate(database)
    writer = VerifiedParquetWriter(output, auto_flush=False)
    for index in range(100):
        generated, verification = _benchmark_record(
            source_index=index,
            text=f"recovery probe row {index}",
            structure_hash=make_structure_hash("recovery", f"row:{index}"),
            framing="symbolic",
        )
        writer.write(generated, verification, split="train")
    pending = writer.prepare_flush()
    assert pending is not None
    gate.begin_batch()
    gate.commit_batch(
        batch_id="probe:0",
        batch_index=0,
        shard_path=pending.final_path.as_posix(),
        shard_sha256=pending.sha256,
        row_count=pending.row_count,
        committed_at="2026-01-01T00:00:00Z",
        run_id="probe",
        stats_json="{}",
    )
    gate.close()
    assert pending.temporary_path.exists()
    assert not pending.final_path.exists()

    started = time.perf_counter()
    recovered_gate = SQLiteDedupGate(database)
    recover_committed_shards(recovered_gate)
    recovered_gate.close()
    recovery_seconds = time.perf_counter() - started

    if not pending.final_path.exists():
        raise AssertionError("recovery did not publish the committed shard")
    if pending.temporary_path.exists():
        raise AssertionError("recovery left the temporary shard behind")
    rows = read_parquet_rows(pending.final_path)
    if len(rows) != 100:
        raise AssertionError("recovery changed the committed row count")
    cleanup_orphan_temporary_shards(root)
    shutil.rmtree(root)
    return {
        "recovered": True,
        "rows": len(rows),
        "seconds": round(recovery_seconds, 6),
        "sha256": pending.sha256,
    }


def run_pipeline_scaling_probe(
    workdir: str | Path,
    *,
    count: int = 10_000,
) -> dict[str, Any]:
    """Exercise run_generation() and measure per-batch SQLite snapshot size."""

    root = Path(workdir) / "pipeline-probe"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    database = root / "dedup.sqlite"
    started = time.perf_counter()
    run = run_generation(
        GenerationConfig(
            master_seed=11,
            count_per_generator=count,
            generator_ids=("msc05_combinations_v1",),
            workers=1,
            dedup_backend="sqlite",
            dedup_path=database,
            output_dir=root / "output",
            manifest_dir=root / "audits",
            task_batch_size=1_000,
            rows_per_shard=1_000,
            saturation_threshold=0.0,
        ),
        run_id="pipeline-probe",
    )
    elapsed = time.perf_counter() - started
    connection = sqlite3.connect(database)
    try:
        lengths = [
            int(row[0])
            for row in connection.execute(
                "SELECT length(stats_json) FROM batches WHERE run_id = ?",
                ("pipeline-probe",),
            ).fetchall()
        ]
    finally:
        connection.close()
    result = {
        "candidates": count,
        "attempted": run.stats.attempted,
        "written": run.stats.written,
        "unique_structures": run.stats.unique_structures,
        "seconds": round(elapsed, 6),
        "max_stats_json_bytes": max(lengths) if lengths else 0,
        "shards": len(run.output_files),
        "database_bytes": database.stat().st_size,
        "saturation_threshold": 0.0,
    }
    shutil.rmtree(root)
    return result


def run_dedup_benchmark(
    *,
    count: int = 1_000_000,
    batch_size: int = 1_000,
    workdir: str | Path,
    keep_database: bool = False,
    write_parquet: bool = True,
    pipeline_probe_count: int = 10_000,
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
    memory_output = workdir / "memory-parquet"
    sqlite_output = workdir / "sqlite-parquet"
    for directory in (memory_output, sqlite_output):
        if directory.exists():
            shutil.rmtree(directory)
    memory_writer = (
        VerifiedParquetWriter(memory_output, auto_flush=False) if write_parquet else None
    )
    sqlite_writer = (
        VerifiedParquetWriter(sqlite_output, auto_flush=False) if write_parquet else None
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
    parquet_seconds = 0.0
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
                continue

            if write_parquet:
                assert memory_writer is not None
                assert sqlite_writer is not None
                started = time.perf_counter()
                _write_accepted_record(
                    memory_writer,
                    source_index=source_index,
                    text=text,
                    structure_hash=structure,
                    framing=framing,
                    split=memory_decision.split or "train",
                )
                _write_accepted_record(
                    sqlite_writer,
                    source_index=source_index,
                    text=text,
                    structure_hash=structure,
                    framing=framing,
                    split=sqlite_decision.split or "train",
                )
                parquet_seconds += time.perf_counter() - started

        memory.commit_batch()
        started = time.perf_counter()
        sqlite.commit_batch()
        sqlite_seconds += time.perf_counter() - started

        if write_parquet:
            assert memory_writer is not None
            assert sqlite_writer is not None
            started = time.perf_counter()
            pending_memory = memory_writer.prepare_flush()
            pending_sqlite = sqlite_writer.prepare_flush()
            if pending_memory is not None:
                memory_writer.commit_pending(pending_memory)
            if pending_sqlite is not None:
                sqlite_writer.commit_pending(pending_sqlite)
            parquet_seconds += time.perf_counter() - started

    memory_files = memory_writer.close() if memory_writer is not None else []
    sqlite_files = sqlite_writer.close() if sqlite_writer is not None else []
    sqlite_count = sqlite.structure_count()
    sqlite.close()
    database_bytes = database_path.stat().st_size

    if memory.structure_count() != sqlite_count:
        raise AssertionError("structure counts differ between backends")
    if memory_rejections != sqlite_rejections:
        raise AssertionError("rejection counts differ between backends")

    row_order_sha256 = None
    row_count = 0
    parquet_bytes = 0
    if write_parquet:
        memory_digest, memory_rows = _row_order_digest(memory_files)
        sqlite_digest, sqlite_rows = _row_order_digest(sqlite_files)
        if memory_digest != sqlite_digest or memory_rows != sqlite_rows:
            raise AssertionError("Parquet row order differs between backends")
        row_order_sha256 = memory_digest
        row_count = memory_rows
        parquet_bytes = sum(path.stat().st_size for path in memory_files)
        if sum(path.stat().st_size for path in sqlite_files) != parquet_bytes:
            raise AssertionError("Parquet shard sizes differ between backends")

    recovery_probe = run_recovery_probe(workdir)
    pipeline_probe = (
        run_pipeline_scaling_probe(workdir, count=pipeline_probe_count)
        if pipeline_probe_count > 0
        else None
    )

    result = {
        "candidates": count,
        "batch_size": batch_size,
        "family_count": family_count,
        "accepted": accepted,
        "memory_seconds": round(memory_seconds, 6),
        "sqlite_seconds": round(sqlite_seconds, 6),
        "parquet_seconds": round(parquet_seconds, 6),
        "memory_rejections": dict(sorted(memory_rejections.items())),
        "sqlite_rejections": dict(sorted(sqlite_rejections.items())),
        "decision_stream_sha256": digest.hexdigest(),
        "row_order_sha256": row_order_sha256,
        "parquet_rows": row_count,
        "parquet_bytes_per_backend": parquet_bytes,
        "structure_count": sqlite_count,
        "sqlite_database_bytes": database_bytes,
        "recovery_probe": recovery_probe,
        "pipeline_probe": pipeline_probe,
        "equivalent": True,
    }

    if not keep_database:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{database_path}{suffix}")
            if candidate.exists():
                candidate.unlink()
    for directory in (memory_output, sqlite_output):
        if directory.exists():
            shutil.rmtree(directory)
    return result


def write_benchmark_result(result: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination
