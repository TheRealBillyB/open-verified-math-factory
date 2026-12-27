from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mathfactory.dedup import make_structure_hash
from mathfactory.models import GeneratedProblem, VerificationResult
from mathfactory.pipeline import GenerationConfig, run_generation
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import (
    DATASET_SCHEMA,
    VerifiedParquetWriter,
    read_parquet_rows,
    validate_parquet_split_isolation,
)


def _generated(generator_id: str = "msc05_combinations_v1") -> GeneratedProblem:
    generator = create_generator(generator_id)
    seed = derive_seed(1, generator_id, 0)
    problem = generator.generate(rng_for(seed), 3)
    return GeneratedProblem(
        problem=problem,
        generator_id=generator_id,
        verifier_id=generator.verifier_id,
        seed=seed,
        structure_hash=make_structure_hash(generator_id, problem.structure_key),
    )


def test_parquet_writer_round_trip(tmp_path: Path) -> None:
    generated = _generated()
    verifier = create_verifier(generated.verifier_id)
    verification = verifier.verify(
        generated.problem,
        generated.problem.final_answer,
        generated.problem.solution_steps,
    )
    writer = VerifiedParquetWriter(tmp_path, rows_per_shard=1)
    writer.write(generated, verification, split="train")
    files = writer.close()

    assert len(files) == 1
    rows = read_parquet_rows(files[0])
    assert len(rows) == 1
    assert tuple(rows[0]) == tuple(DATASET_SCHEMA.names)
    assert rows[0]["verification_level"] == "L3_STEPS_SYMBOLIC"
    assert rows[0]["provenance"] == "programmatic_only"
    assert rows[0]["seed"] == generated.seed


def test_unverified_row_cannot_be_written(tmp_path: Path) -> None:
    generated = _generated()
    writer = VerifiedParquetWriter(tmp_path)
    with pytest.raises(ValueError, match="unverified"):
        writer.write(
            generated,
            VerificationResult(passed=False, verifier_id=generated.verifier_id),
            split="train",
        )


def test_writer_rejects_unverified_solution_steps(tmp_path: Path) -> None:
    generated = _generated()
    verifier = create_verifier(generated.verifier_id)
    answer_only = verifier.verify(
        generated.problem,
        generated.problem.final_answer,
        steps=None,
    )
    assert answer_only.verification_level.value == "L2_ANSWER_SYMBOLIC"
    writer = VerifiedParquetWriter(tmp_path)
    with pytest.raises(ValueError, match="solution steps"):
        writer.write(generated, answer_only, split="train")


def test_writer_rejects_verification_for_a_different_answer(tmp_path: Path) -> None:
    generated = _generated()
    verifier = create_verifier(generated.verifier_id)
    verification = verifier.verify(
        generated.problem,
        generated.problem.final_answer,
        generated.problem.solution_steps,
    )
    altered = replace(
        generated,
        problem=replace(generated.problem, final_answer="999999999"),
    )
    writer = VerifiedParquetWriter(tmp_path)
    with pytest.raises(ValueError, match="does not certify"):
        writer.write(altered, verification, split="train")

    with pytest.raises(ValueError, match="different verifier"):
        writer.write(
            generated,
            replace(verification, verifier_id="different_verifier_v1"),
            split="train",
        )

    altered_problem = replace(
        generated,
        problem=replace(generated.problem, problem="a different problem"),
    )
    with pytest.raises(ValueError, match="stored problem"):
        writer.write(altered_problem, verification, split="train")

    altered_steps = replace(
        generated,
        problem=replace(
            generated.problem,
            solution_steps=("a different derivation step",),
        ),
    )
    with pytest.raises(ValueError, match="solution steps"):
        writer.write(altered_steps, verification, split="train")


def test_saturation_stops_scheduling(tmp_path: Path) -> None:
    config = GenerationConfig(
        master_seed=5,
        count_per_generator=50,
        generator_ids=("msc05_combinations_v1",),
        workers=1,
        output_dir=tmp_path / "outputs",
        manifest_dir=tmp_path / "audits",
        task_batch_size=2,
        saturation_window_size=2,
        saturation_threshold=1.0,
        saturation_consecutive_windows=1,
    )
    run = run_generation(config, run_id="saturation-test")
    assert run.stats.attempted < 50
    assert run.stats.skipped["saturation_stop"] > 0
    saturation = run.manifest["saturation"]["msc05_combinations_v1"]
    assert saturation["saturated"]


def test_pipeline_writes_manifest_and_rlvr_round_trip(tmp_path: Path) -> None:
    from mathfactory_rlvr import verify_answer, verify_answer_details

    config = GenerationConfig(
        master_seed=5,
        count_per_generator=10,
        generator_ids=("msc05_combinations_v1",),
        workers=1,
        output_dir=tmp_path / "outputs",
        manifest_dir=tmp_path / "audits",
        rows_per_shard=3,
    )
    run = run_generation(config, run_id="test-run")
    assert run.stats.attempted == 10
    assert run.stats.verified == 10
    assert run.manifest_path.exists()
    assert run.output_files
    assert run.manifest["outputs"][0]["sha256"]

    row = read_parquet_rows(run.output_files[0])[0]
    assert verify_answer(row, row["final_answer"])
    assert not verify_answer(row, "999999999")
    details = verify_answer_details(row, row["final_answer"])
    assert details["verification_level"] == "L2_ANSWER_SYMBOLIC"

    steps = row["solution_steps"]
    step_details = verify_answer_details(row, row["final_answer"], steps=steps)
    assert step_details["passed"]
    assert step_details["verification_level"] == "L3_STEPS_SYMBOLIC"
    assert verify_answer(row, row["final_answer"], steps=steps)
    assert not verify_answer(
        row,
        row["final_answer"],
        steps=(*steps, "invalid extra step"),
    )

    manifest = json.loads(run.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["master_seed"] == 5
    assert manifest["stats"]["written"] == run.stats.written


def test_worker_count_does_not_change_row_order(tmp_path: Path) -> None:
    common = {
        "master_seed": 11,
        "count_per_generator": 25,
        "generator_ids": (
            "msc05_combinations_v1",
            "msc15_linear_system_v1",
            "msc26_polynomial_derivative_v1",
        ),
        "task_batch_size": 16,
    }
    single = run_generation(
        GenerationConfig(
            **common,
            workers=1,
            output_dir=tmp_path / "single-output",
            manifest_dir=tmp_path / "single-audits",
        ),
        run_id="single",
    )
    multiple = run_generation(
        GenerationConfig(
            **common,
            workers=2,
            output_dir=tmp_path / "multi-output",
            manifest_dir=tmp_path / "multi-audits",
        ),
        run_id="multiple",
    )

    single_rows = [row for path in single.output_files for row in read_parquet_rows(path)]
    multiple_rows = [row for path in multiple.output_files for row in read_parquet_rows(path)]
    assert [row["id"] for row in single_rows] == [row["id"] for row in multiple_rows]
    assert [row["split"] for row in single_rows] == [row["split"] for row in multiple_rows]


def test_split_policy_is_stable_across_master_seeds(tmp_path: Path) -> None:
    common = {
        "count_per_generator": 50,
        "difficulty": 2,
        "generator_ids": ("msc05_combinations_v1",),
        "task_batch_size": 16,
    }
    first = run_generation(
        GenerationConfig(
            **common,
            master_seed=0,
            output_dir=tmp_path / "seed-zero",
            manifest_dir=tmp_path / "seed-zero-audits",
        ),
        run_id="seed-zero",
    )
    second = run_generation(
        GenerationConfig(
            **common,
            master_seed=1,
            output_dir=tmp_path / "seed-one",
            manifest_dir=tmp_path / "seed-one-audits",
        ),
        run_id="seed-one",
    )

    first_splits = {
        row["structure_hash"]: row["split"]
        for path in first.output_files
        for row in read_parquet_rows(path)
    }
    second_splits = {
        row["structure_hash"]: row["split"]
        for path in second.output_files
        for row in read_parquet_rows(path)
    }
    common_structures = set(first_splits) & set(second_splits)
    assert common_structures
    assert all(
        first_splits[structure] == second_splits[structure] for structure in common_structures
    )
    combined = validate_parquet_split_isolation([*first.output_files, *second.output_files])
    assert combined["overlap"] == 0


def test_exported_split_validation_detects_leakage(tmp_path: Path) -> None:
    generated = _generated()
    verifier = create_verifier(generated.verifier_id)
    verification = verifier.verify(
        generated.problem,
        generated.problem.final_answer,
        generated.problem.solution_steps,
    )
    train_writer = VerifiedParquetWriter(tmp_path / "train")
    train_writer.write(generated, verification, split="train")
    test_writer = VerifiedParquetWriter(tmp_path / "test")
    test_writer.write(generated, verification, split="test")

    with pytest.raises(AssertionError, match="leakage"):
        validate_parquet_split_isolation([*train_writer.close(), *test_writer.close()])


def test_preflight_selftest_is_recorded(tmp_path: Path) -> None:
    config = GenerationConfig(
        master_seed=3,
        count_per_generator=1,
        generator_ids=("msc05_combinations_v1",),
        output_dir=tmp_path / "outputs",
        manifest_dir=tmp_path / "audits",
        require_selftest=True,
        selftest_samples=5,
    )
    run = run_generation(config, run_id="preflight")
    assert run.manifest["selftest"]
    assert run.manifest["selftest"][0]["passed"]
    assert run.manifest["selftest"][0]["samples"] == 5
