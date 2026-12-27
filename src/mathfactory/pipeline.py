"""End-to-end deterministic generation, verification, deduplication, and export."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .audit import create_manifest, new_run_id, utc_timestamp, write_manifest
from .dedup import (
    DATASET_SPLIT_POLICY_VERSION,
    DATASET_SPLIT_SEED,
    DATASET_TEST_FRACTION,
    DedupGate,
    SplitAssigner,
    make_structure_hash,
)
from .metrics import RunStats, SaturationTracker
from .models import GeneratedProblem, RawProblem, VerificationLevel, VerificationResult
from .registry import create_generator, create_verifier, generator_ids, load_builtin_plugins
from .seeding import derive_seed, rng_for
from .storage import VerifiedParquetWriter, validate_parquet_split_isolation


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    master_seed: int = 0
    count_per_generator: int = 100
    generator_ids: tuple[str, ...] = ()
    difficulty: int | None = None
    workers: int = 1
    output_dir: Path = Path("outputs/tier1")
    manifest_dir: Path = Path("audits/generation")
    framing_cap: int = 5
    rows_per_shard: int = 100_000
    task_batch_size: int = 1000
    saturation_window_size: int = 1000
    saturation_threshold: float = 0.15
    saturation_consecutive_windows: int = 2
    require_selftest: bool = False
    selftest_samples: int = 1000

    def __post_init__(self) -> None:
        if self.count_per_generator < 0:
            raise ValueError("count_per_generator cannot be negative")
        if self.workers < 1:
            raise ValueError("workers must be positive")
        if self.difficulty is not None and not 1 <= self.difficulty <= 10:
            raise ValueError("difficulty must be between 1 and 10")
        if self.framing_cap < 1:
            raise ValueError("framing_cap must be positive")
        if self.rows_per_shard < 1:
            raise ValueError("rows_per_shard must be positive")
        if self.task_batch_size < 1:
            raise ValueError("task_batch_size must be positive")
        if self.saturation_window_size < 1:
            raise ValueError("saturation_window_size must be positive")
        if not 0.0 <= self.saturation_threshold <= 1.0:
            raise ValueError("saturation_threshold must be between 0 and 1")
        if self.saturation_consecutive_windows < 1:
            raise ValueError("saturation_consecutive_windows must be positive")
        if self.selftest_samples < 1:
            raise ValueError("selftest_samples must be positive")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["output_dir"] = self.output_dir.as_posix()
        value["manifest_dir"] = self.manifest_dir.as_posix()
        return value


@dataclass(frozen=True, slots=True)
class GenerationRun:
    run_id: str
    manifest_path: Path
    output_files: tuple[Path, ...]
    stats: RunStats
    manifest: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FuzzReport:
    generator_id: str
    samples: int
    passed: bool
    failures: tuple[str, ...]
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _Task:
    generator_id: str
    index: int
    seed: int
    difficulty: int


@dataclass(frozen=True, slots=True)
class _TaskResult:
    generator_id: str
    verifier_id: str
    index: int
    seed: int
    problem: RawProblem
    verification: VerificationResult


@dataclass(slots=True)
class _RunState:
    stats: RunStats = field(default_factory=RunStats)
    saturation: dict[str, SaturationTracker] = field(default_factory=dict)


def _worker_initialize() -> None:
    load_builtin_plugins()


def _generate_task(task: _Task) -> _TaskResult:
    generator = create_generator(task.generator_id)
    problem = generator.generate(rng_for(task.seed), task.difficulty)
    verifier = create_verifier(generator.verifier_id)
    verification = verifier.verify(
        problem,
        problem.final_answer,
        problem.solution_steps,
    )
    return _TaskResult(
        generator_id=task.generator_id,
        verifier_id=generator.verifier_id,
        index=task.index,
        seed=task.seed,
        problem=problem,
        verification=verification,
    )


def _difficulty_for(seed: int, low: int, high: int) -> int:
    return rng_for(seed).randint(low, high)


def _tasks_for(config: GenerationConfig) -> list[_Task]:
    selected = config.generator_ids or generator_ids()
    tasks: list[_Task] = []
    for generator_id in selected:
        generator = create_generator(generator_id)
        low, high = generator.difficulty_range
        for index in range(config.count_per_generator):
            seed = derive_seed(config.master_seed, generator_id, index)
            difficulty = (
                config.difficulty
                if config.difficulty is not None
                else _difficulty_for(seed, low, high)
            )
            tasks.append(_Task(generator_id, index, seed, difficulty))
    return tasks


def _iter_runnable_batches(
    tasks: list[_Task],
    state: _RunState,
    *,
    batch_size: int,
) -> Iterable[list[_Task]]:
    """Yield fixed batches, skipping saturated generators at batch boundaries."""

    for start in range(0, len(tasks), batch_size):
        runnable: list[_Task] = []
        for task in tasks[start : start + batch_size]:
            tracker = state.saturation.get(task.generator_id)
            if tracker is not None and tracker.saturated:
                state.stats.record_skip("saturation_stop")
                continue
            runnable.append(task)
        if runnable:
            yield runnable


def _run_batches(
    batches: Iterable[list[_Task]],
    workers: int,
) -> Iterable[_TaskResult]:
    """Execute batches in order; worker count cannot affect result order."""

    if workers == 1:
        for batch in batches:
            yield from map(_generate_task, batch)
        return

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_initialize,
    ) as executor:
        for batch in batches:
            yield from executor.map(_generate_task, batch, chunksize=1)


def run_generation(config: GenerationConfig, *, run_id: str | None = None) -> GenerationRun:
    load_builtin_plugins()
    selected = config.generator_ids or generator_ids()
    if not selected:
        raise ValueError("no generators registered")
    for generator_id in selected:
        create_generator(generator_id)

    selftest_reports: list[dict[str, Any]] = []
    if config.require_selftest:
        for generator_id in selected:
            report = run_selftest(
                generator_id=generator_id,
                samples=config.selftest_samples,
                master_seed=config.master_seed,
                difficulty=config.difficulty,
            )
            selftest_reports.append(report.to_dict())
            if not report.passed:
                raise RuntimeError(
                    f"generator {generator_id} failed preflight self-test: {report.failures}"
                )

    actual_run_id = run_id or new_run_id(config.master_seed)
    run_output_dir = config.output_dir / actual_run_id
    manifest_path = config.manifest_dir / f"{actual_run_id}.json"
    if run_output_dir.exists() or manifest_path.exists():
        raise FileExistsError(f"run_id already exists: {actual_run_id}; choose a new run ID")
    started_at = utc_timestamp()
    state = _RunState()
    gate = DedupGate(
        framing_cap=config.framing_cap,
        split_assigner=SplitAssigner(
            test_fraction=DATASET_TEST_FRACTION,
            seed=DATASET_SPLIT_SEED,
        ),
    )
    writer = VerifiedParquetWriter(
        run_output_dir,
        rows_per_shard=config.rows_per_shard,
    )
    tasks = _tasks_for(config)
    effective_workers = min(config.workers, len(tasks)) if tasks else 1
    batches = _iter_runnable_batches(
        tasks,
        state,
        batch_size=config.task_batch_size,
    )
    for result in _run_batches(batches, effective_workers):
        _consume_result(
            result,
            state=state,
            gate=gate,
            writer=writer,
            config=config,
        )

    output_files = writer.close()
    split_isolation = validate_parquet_split_isolation(output_files)
    finished_at = utc_timestamp()
    manifest = create_manifest(
        run_id=actual_run_id,
        config=config.to_dict(),
        stats=state.stats,
        output_files=output_files,
        started_at=started_at,
        finished_at=finished_at,
        dedup_state={
            "structure_count": len(gate.structures),
            "framing_cap": gate.framing_cap,
            "split_policy": {
                "version": DATASET_SPLIT_POLICY_VERSION,
                "seed": DATASET_SPLIT_SEED,
                "test_fraction": DATASET_TEST_FRACTION,
            },
            "exported_split_isolation": split_isolation,
        },
        saturation={
            generator_id: {
                "saturated": tracker.saturated,
                "low_windows": tracker.low_windows,
                "windows_observed": len(tracker.window_results),
                "last_windows": [asdict(window) for window in tracker.window_results[-5:]],
            }
            for generator_id, tracker in sorted(state.saturation.items())
        },
        selftest_reports=selftest_reports,
    )
    manifest_path = write_manifest(manifest_path, manifest)
    return GenerationRun(
        run_id=actual_run_id,
        manifest_path=manifest_path,
        output_files=tuple(output_files),
        stats=state.stats,
        manifest=manifest,
    )


def _consume_result(
    result: _TaskResult,
    *,
    state: _RunState,
    gate: DedupGate,
    writer: VerifiedParquetWriter,
    config: GenerationConfig,
) -> None:
    state.stats.record_attempt()
    structure_hash = make_structure_hash(
        result.generator_id,
        result.problem.structure_key,
    )
    tracker = state.saturation.setdefault(
        result.generator_id,
        SaturationTracker(
            window_size=config.saturation_window_size,
            threshold=config.saturation_threshold,
            consecutive_windows=config.saturation_consecutive_windows,
        ),
    )
    tracker.add(structure_hash)

    if not result.verification.passed:
        state.stats.record_rejection("verification_failed")
        return

    generated = GeneratedProblem(
        problem=result.problem,
        generator_id=result.generator_id,
        verifier_id=result.verifier_id,
        seed=result.seed,
        structure_hash=structure_hash,
    )
    state.stats.record_verified(structure_hash=structure_hash)

    decision = gate.check_and_add(
        problem_text=result.problem.problem,
        structure_hash=structure_hash,
        framing_type=result.problem.framing_type,
    )
    if not decision.accepted:
        state.stats.record_rejection(decision.reason)
        return
    if decision.split is None:
        raise RuntimeError("accepted dedup decision did not include a split")

    writer.write(generated, result.verification, split=decision.split)
    state.stats.record_written(
        branch_name=result.problem.branch_name,
        difficulty=result.problem.difficulty,
        verification_level=result.verification.verification_level.value,
    )


def _mutated_candidate(problem: RawProblem) -> str:
    if problem.answer_format == "exact_int":
        return str(int(problem.final_answer) + 1)
    if problem.answer_format == "matrix":
        value = json.loads(problem.final_answer)
        value[0][0] = int(value[0][0]) + 1
        return json.dumps(value, separators=(",", ":"))
    if problem.answer_format == "sympy_expr":
        return f"({problem.final_answer}) + 1"
    return f"{problem.final_answer}__incorrect"


def run_selftest(
    *,
    generator_id: str,
    samples: int = 1000,
    master_seed: int = 0,
    difficulty: int | None = None,
) -> FuzzReport:
    if samples < 1:
        raise ValueError("samples must be positive")
    if difficulty is not None and not 1 <= difficulty <= 10:
        raise ValueError("difficulty must be between 1 and 10")
    load_builtin_plugins()
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    low, high = generator.difficulty_range
    failures: list[str] = []
    started = time.perf_counter()

    for index in range(samples):
        seed = derive_seed(master_seed, generator_id, index)
        sample_difficulty = (
            difficulty if difficulty is not None else _difficulty_for(seed, low, high)
        )
        try:
            problem = generator.generate(rng_for(seed), sample_difficulty)
            result = verifier.verify(
                problem,
                problem.final_answer,
                problem.solution_steps,
            )
            if result.verifier_id != generator.verifier_id:
                failures.append(
                    f"sample {index}: verifier returned {result.verifier_id}, "
                    f"expected {generator.verifier_id}"
                )
            if not result.passed:
                failures.append(f"sample {index}: generated answer rejected: {result.errors}")
            elif problem.solution_steps and (
                result.verification_level is not VerificationLevel.L3_STEPS_SYMBOLIC
            ):
                failures.append(f"sample {index}: supplied steps did not reach L3")

            mutant = _mutated_candidate(problem)
            mutant_result = verifier.verify(problem, mutant)
            if mutant_result.passed:
                failures.append(f"sample {index}: incorrect candidate accepted")

            if index == 0 and problem.solution_steps:
                bad_steps = tuple(problem.solution_steps) + ("unverified extra step",)
                step_result = verifier.verify(
                    problem,
                    problem.final_answer,
                    bad_steps,
                )
                if step_result.passed:
                    failures.append("sample 0: invalid extra derivation step accepted")
        except Exception as exc:
            failures.append(f"sample {index}: {type(exc).__name__}: {exc}")
        if len(failures) >= 20:
            break

    return FuzzReport(
        generator_id=generator_id,
        samples=samples,
        passed=not failures,
        failures=tuple(failures),
        duration_seconds=time.perf_counter() - started,
    )


def default_worker_count() -> int:
    return max(1, min(24, os.cpu_count() or 1))
