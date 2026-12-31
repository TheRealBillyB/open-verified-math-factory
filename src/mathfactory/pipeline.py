"""End-to-end deterministic generation, verification, deduplication, and export."""

from __future__ import annotations

import hashlib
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
from .dedup_sqlite import (
    SQLiteDedupGate,
    cleanup_orphan_temporary_shards,
    recover_committed_shards,
)
from .metrics import RunStats, SaturationTracker
from .models import GeneratedProblem, RawProblem, VerificationLevel, VerificationResult
from .registry import create_generator, create_verifier, generator_ids, load_builtin_plugins
from .seeding import derive_seed, rng_for
from .storage import (
    VerifiedParquetWriter,
    next_shard_index,
    sha256_file,
    validate_parquet_split_isolation,
)


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    master_seed: int = 0
    count_per_generator: int = 100
    generator_ids: tuple[str, ...] = ()
    difficulty: int | None = None
    workers: int = 1
    output_dir: Path = Path("outputs/tier1")
    manifest_dir: Path = Path("audits/generation")
    dedup_backend: str = "memory"
    dedup_path: Path | None = None
    framing_cap: int = 5
    rows_per_shard: int = 100_000
    task_batch_size: int = 10_000
    saturation_window_size: int = 1000
    saturation_threshold: float = 0.15
    saturation_consecutive_windows: int = 2
    require_selftest: bool = False
    selftest_samples: int = 1000
    include_diagrams: bool = False

    def __post_init__(self) -> None:
        if self.count_per_generator < 0:
            raise ValueError("count_per_generator cannot be negative")
        if self.workers < 1:
            raise ValueError("workers must be positive")
        if self.difficulty is not None and not 1 <= self.difficulty <= 10:
            raise ValueError("difficulty must be between 1 and 10")
        if self.dedup_backend not in {"memory", "sqlite"}:
            raise ValueError("dedup_backend must be 'memory' or 'sqlite'")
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
        value["dedup_path"] = self.dedup_path.as_posix() if self.dedup_path is not None else None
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
    include_diagrams: bool = False


@dataclass(frozen=True, slots=True)
class _TaskResult:
    generator_id: str
    verifier_id: str
    index: int
    seed: int
    problem: RawProblem
    verification: VerificationResult
    has_diagram: bool = False
    diagram_svg: str | None = None
    diagram_png: bytes | None = None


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
    has_diagram = False
    diagram_svg = None
    diagram_png = None
    if task.include_diagrams:
        from .diagrams import (
            render_diagram_png,
            render_diagram_svg,
            supports_diagram,
        )

        if problem.problem_spec is None or not supports_diagram(problem.problem_spec):
            raise ValueError(f"generator {task.generator_id} does not support diagrams")
        has_diagram = True
        diagram_svg = render_diagram_svg(problem.problem_spec)
        diagram_png = render_diagram_png(problem.problem_spec)
    return _TaskResult(
        generator_id=task.generator_id,
        verifier_id=generator.verifier_id,
        index=task.index,
        seed=task.seed,
        problem=problem,
        verification=verification,
        has_diagram=has_diagram,
        diagram_svg=diagram_svg,
        diagram_png=diagram_png,
    )


def _difficulty_for(seed: int, low: int, high: int) -> int:
    difficulty_seed = derive_seed(seed, "difficulty", 0)
    return rng_for(difficulty_seed).randint(low, high)


def _tasks_for(config: GenerationConfig) -> list[_Task]:
    selected = config.generator_ids or generator_ids()
    tasks: list[_Task] = []
    for generator_id in selected:
        generator = create_generator(generator_id)
        low, high = generator.difficulty_range
        seed_scope = getattr(generator, "seed_scope", None) or generator_id
        for index in range(config.count_per_generator):
            seed = derive_seed(config.master_seed, seed_scope, index)
            difficulty = (
                config.difficulty
                if config.difficulty is not None
                else _difficulty_for(seed, low, high)
            )
            tasks.append(
                _Task(
                    generator_id,
                    index,
                    seed,
                    difficulty,
                    include_diagrams=config.include_diagrams,
                )
            )
    return tasks


def _iter_runnable_batches(
    tasks: list[_Task],
    state: _RunState,
    *,
    batch_size: int,
    skip_indices: set[int] | frozenset[int] = frozenset(),
) -> Iterable[tuple[int, list[_Task]]]:
    """Yield fixed batches, skipping saturated generators at batch boundaries."""

    for batch_index, start in enumerate(range(0, len(tasks), batch_size)):
        if batch_index in skip_indices:
            continue
        runnable: list[_Task] = []
        for task in tasks[start : start + batch_size]:
            tracker = state.saturation.get(task.generator_id)
            if tracker is not None and tracker.saturated:
                state.stats.record_skip("saturation_stop")
                continue
            runnable.append(task)
        yield batch_index, runnable


class _BatchRunner:
    """Execute fixed batches in order with an optional reusable process pool."""

    def __init__(self, workers: int) -> None:
        self._executor = (
            ProcessPoolExecutor(
                max_workers=workers,
                initializer=_worker_initialize,
            )
            if workers > 1
            else None
        )

    def run(self, batch: list[_Task]) -> Iterable[_TaskResult]:
        if self._executor is None:
            yield from map(_generate_task, batch)
        else:
            yield from self._executor.map(_generate_task, batch, chunksize=1)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)


def _resume_config_sha256(config: GenerationConfig) -> str:
    data = config.to_dict()
    for key in ("workers", "require_selftest", "selftest_samples"):
        data.pop(key, None)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _restore_run_state(
    gate: DedupGate | SQLiteDedupGate,
    run_id: str,
    config: GenerationConfig,
    selected: tuple[str, ...],
) -> _RunState:
    stats = gate.load_run_stats(run_id) if isinstance(gate, SQLiteDedupGate) else RunStats()
    state = _RunState(stats=stats)
    saved_saturation = (
        gate.load_saturation_state(run_id) if isinstance(gate, SQLiteDedupGate) else {}
    )
    for generator_id in selected:
        novelty = None
        if isinstance(gate, SQLiteDedupGate):

            def novelty(
                structure_hash: str,
                gid: str = generator_id,
            ) -> bool:
                return gate.mark_attempt_structure(gid, structure_hash)

        snapshot = saved_saturation.get(generator_id)
        if snapshot is not None:
            tracker = SaturationTracker.from_snapshot(
                snapshot,
                window_size=config.saturation_window_size,
                threshold=config.saturation_threshold,
                consecutive_windows=config.saturation_consecutive_windows,
                novelty=novelty,
            )
        else:
            tracker = SaturationTracker(
                window_size=config.saturation_window_size,
                threshold=config.saturation_threshold,
                consecutive_windows=config.saturation_consecutive_windows,
                novelty=novelty,
            )
        state.saturation[generator_id] = tracker
    return state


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
    split_assigner = SplitAssigner(
        test_fraction=DATASET_TEST_FRACTION,
        seed=DATASET_SPLIT_SEED,
    )
    resume_config_hash = _resume_config_sha256(config)
    resume = False
    committed_indices: set[int] = set()
    dedup_path: Path | None = None

    if config.dedup_backend == "sqlite":
        dedup_path = config.dedup_path or (config.output_dir / "dedup.sqlite")
        gate = SQLiteDedupGate(
            dedup_path,
            framing_cap=config.framing_cap,
            split_assigner=split_assigner,
        )
        recover_committed_shards(gate)
        existing_run = gate.get_run(actual_run_id)
        if manifest_path.exists():
            raise FileExistsError(f"run_id already exists: {actual_run_id}; choose a new run ID")
        if existing_run is not None:
            if existing_run["resume_config_sha256"] != resume_config_hash:
                raise ValueError(f"run_id {actual_run_id} exists with a different configuration")
            resume = True
            started_at = str(existing_run["started_at"])
            cleanup_orphan_temporary_shards(
                run_output_dir,
                gate.committed_shard_paths(),
            )
        else:
            if run_output_dir.exists():
                raise FileExistsError(
                    f"run_id already exists: {actual_run_id}; choose a new run ID"
                )
            started_at = utc_timestamp()
            gate.create_run(
                run_id=actual_run_id,
                resume_config_sha256=resume_config_hash,
                config_json=json.dumps(config.to_dict(), sort_keys=True),
                started_at=started_at,
                manifest_path=manifest_path.as_posix(),
            )
        committed_indices = gate.committed_batch_indices(actual_run_id)
    else:
        if run_output_dir.exists() or manifest_path.exists():
            raise FileExistsError(f"run_id already exists: {actual_run_id}; choose a new run ID")
        started_at = utc_timestamp()
        gate = DedupGate(
            framing_cap=config.framing_cap,
            split_assigner=split_assigner,
        )

    if isinstance(gate, SQLiteDedupGate):
        gate.set_run_context(actual_run_id)
    state = _restore_run_state(gate, actual_run_id, config, selected)
    writer = VerifiedParquetWriter(
        run_output_dir,
        rows_per_shard=config.rows_per_shard,
        auto_flush=False,
        start_shard_index=next_shard_index(run_output_dir),
    )
    tasks = _tasks_for(config)
    effective_workers = min(config.workers, len(tasks)) if tasks else 1
    batches = _iter_runnable_batches(
        tasks,
        state,
        batch_size=min(config.task_batch_size, config.rows_per_shard),
        skip_indices=committed_indices,
    )
    runner = _BatchRunner(effective_workers)
    completed = False
    cumulative_stats = state.stats
    try:
        batch_iterator = iter(batches)
        while True:
            batch_stats = RunStats()
            state.stats = batch_stats
            try:
                batch_index, batch = next(batch_iterator)
            except StopIteration:
                state.stats = cumulative_stats
                break
            batch_id = f"{actual_run_id}:{batch_index}"
            gate.begin_batch()
            pending = None
            committed = False
            try:
                for result in runner.run(batch):
                    _consume_result(
                        result,
                        state=state,
                        gate=gate,
                        writer=writer,
                        config=config,
                    )
                if isinstance(gate, SQLiteDedupGate):
                    pending = writer.prepare_flush()
                    # Mark the commit as attempted before calling SQLite. If the
                    # process dies during commit, the temporary shard is retained
                    # and the recovery path decides whether it was committed.
                    committed = True
                    gate.save_saturation_state(
                        actual_run_id,
                        {
                            generator_id: tracker.to_snapshot()
                            for generator_id, tracker in state.saturation.items()
                        },
                    )
                    gate.commit_batch(
                        batch_id=batch_id,
                        batch_index=batch_index,
                        shard_path=(pending.final_path.as_posix() if pending is not None else None),
                        shard_sha256=pending.sha256 if pending is not None else None,
                        row_count=pending.row_count if pending is not None else 0,
                        committed_at=utc_timestamp(),
                        run_id=actual_run_id,
                        stats_json=json.dumps(
                            batch_stats.to_snapshot(),
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    )
                    if pending is not None:
                        writer.commit_pending(pending)
                        gate.mark_shard_published(batch_id)
                else:
                    gate.commit_batch()
                    writer.flush()
            except Exception:
                if pending is not None and not committed:
                    writer.discard_pending(pending)
                if not committed:
                    gate.rollback_batch()
                raise
            cumulative_stats.merge_from(batch_stats)
            state.stats = cumulative_stats
        completed = True
    finally:
        runner.close()
        if not completed:
            gate.close()

    try:
        new_output_files = writer.close()
        if isinstance(gate, SQLiteDedupGate):
            output_paths = {path.as_posix() for path in new_output_files} | set(
                gate.committed_shards_for_run(actual_run_id)
            )
            output_files = [Path(path) for path in sorted(output_paths)]
        else:
            output_files = new_output_files
        structure_count = gate.structure_count()
        finished_at = utc_timestamp()
        if isinstance(gate, SQLiteDedupGate):
            gate.finish_run(
                run_id=actual_run_id,
                finished_at=finished_at,
                manifest_path=manifest_path.as_posix(),
                stats_json=json.dumps(
                    state.stats.to_snapshot(),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
    finally:
        gate.close()

    dedup_database_sha256 = sha256_file(dedup_path) if dedup_path is not None else None
    split_isolation = validate_parquet_split_isolation(output_files)
    manifest = create_manifest(
        run_id=actual_run_id,
        config=config.to_dict(),
        stats=state.stats,
        output_files=output_files,
        started_at=started_at,
        finished_at=finished_at,
        dedup_state={
            "backend": config.dedup_backend,
            "resumed": resume,
            "structure_count": structure_count,
            "framing_cap": gate.framing_cap,
            "split_policy": {
                "version": DATASET_SPLIT_POLICY_VERSION,
                "seed": DATASET_SPLIT_SEED,
                "test_fraction": DATASET_TEST_FRACTION,
            },
            "exported_split_isolation": split_isolation,
            "database_path": dedup_path.as_posix() if dedup_path is not None else None,
            "database_sha256": dedup_database_sha256,
        },
        saturation={
            generator_id: {
                "saturated": tracker.saturated,
                "low_windows": tracker.low_windows,
                "windows_observed": tracker.windows_observed,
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
    structure_hash = make_structure_hash(
        result.problem.structure_family or result.generator_id,
        result.problem.structure_key,
    )
    state.stats.record_attempt()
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
    state.stats.record_verified(is_new=gate.mark_verified_structure(structure_hash))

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

    writer.write(
        generated,
        result.verification,
        split=decision.split,
        has_diagram=result.has_diagram,
        diagram_svg=result.diagram_svg,
        diagram_png=result.diagram_png,
    )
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
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    failures: list[str] = []
    started = time.perf_counter()

    for index in range(samples):
        seed = derive_seed(master_seed, seed_scope, index)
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
