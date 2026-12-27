from __future__ import annotations

import pytest

from mathfactory.dedup import make_structure_hash
from mathfactory.models import VerificationLevel
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for


@pytest.mark.parametrize("generator_id", generator_ids())
def test_generator_is_deterministic_and_independently_verified(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed = derive_seed(123, generator_id, 7)
    low, high = generator.difficulty_range
    difficulty = (low + high) // 2

    first = generator.generate(rng_for(seed), difficulty)
    second = generator.generate(rng_for(seed), difficulty)
    assert first == second

    result = verifier.verify(first, first.final_answer, first.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    assert result.checks


@pytest.mark.parametrize("generator_id", generator_ids())
def test_verifier_rejects_mutant_answer_and_steps(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed = derive_seed(99, generator_id, 0)
    problem = generator.generate(rng_for(seed), 5)

    if problem.answer_format == "exact_int":
        mutant = str(int(problem.final_answer) + 1)
    elif problem.answer_format == "sympy_expr":
        mutant = f"({problem.final_answer}) + 1"
    else:
        mutant = problem.final_answer.replace("[[", "[[999, ", 1)

    assert not verifier.verify(problem, mutant).passed
    bad_steps = tuple(problem.solution_steps) + ("invalid extra step",)
    assert not verifier.verify(problem, problem.final_answer, bad_steps).passed


def test_linear_framings_share_spec_and_structure() -> None:
    seed = 123456
    symbolic = create_generator("msc15_linear_system_v1").generate(rng_for(seed), 4)
    word = create_generator("msc15_linear_system_word_v1").generate(rng_for(seed), 4)

    assert symbolic.problem_spec == word.problem_spec
    assert symbolic.spec_hash == word.spec_hash
    assert symbolic.structure_key == word.structure_key
    assert symbolic.structure_family == word.structure_family
    assert make_structure_hash(
        symbolic.structure_family,
        symbolic.structure_key,
    ) == make_structure_hash(word.structure_family, word.structure_key)
    assert symbolic.framing_type == "symbolic"
    assert word.framing_type == "word_problem"
    assert symbolic.problem != word.problem

    verifier = create_verifier("msc15_linear_system_verifier_v1")
    symbolic_result = verifier.verify(
        symbolic,
        symbolic.final_answer,
        symbolic.solution_steps,
    )
    word_result = verifier.verify(word, word.final_answer, word.solution_steps)
    assert symbolic_result.passed, symbolic_result.errors
    assert word_result.passed, word_result.errors


def test_linear_framing_splits_match_across_seeds() -> None:
    from mathfactory.dedup import SplitAssigner

    assigner = SplitAssigner()
    for index in range(200):
        seed = derive_seed(0, "msc15_linear_system_v1", index)
        symbolic = create_generator("msc15_linear_system_v1").generate(
            rng_for(seed),
            3,
        )
        word = create_generator("msc15_linear_system_word_v1").generate(
            rng_for(seed),
            3,
        )
        symbolic_hash = make_structure_hash(
            symbolic.structure_family,
            symbolic.structure_key,
        )
        word_hash = make_structure_hash(word.structure_family, word.structure_key)
        assert symbolic_hash == word_hash
        assert assigner.split_for(symbolic_hash) == assigner.split_for(word_hash)


@pytest.mark.parametrize("generator_id", generator_ids())
def test_selftest_and_generation_share_rng_sequence(generator_id: str) -> None:
    from mathfactory.pipeline import (
        GenerationConfig,
        _difficulty_for,
        _generate_task,
        _tasks_for,
    )

    master_seed = 2026
    index = 9
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(master_seed, seed_scope, index)
    low, high = generator.difficulty_range
    difficulty = _difficulty_for(seed, low, high)
    expected = generator.generate(rng_for(seed), difficulty)

    task = _tasks_for(
        GenerationConfig(
            master_seed=master_seed,
            count_per_generator=index + 1,
            generator_ids=(generator_id,),
        )
    )[index]
    assert task.seed == seed
    assert task.difficulty == difficulty
    assert _generate_task(task).problem == expected


def test_selftest_honors_explicit_difficulty() -> None:
    from mathfactory.pipeline import run_selftest

    report = run_selftest(
        generator_id="msc15_linear_system_v1",
        samples=25,
        master_seed=42,
        difficulty=3,
    )
    assert report.passed, report.failures


@pytest.mark.parametrize("generator_id", generator_ids())
def test_selftest_smoke(generator_id: str) -> None:
    from mathfactory.pipeline import run_selftest

    report = run_selftest(generator_id=generator_id, samples=25, master_seed=42)
    assert report.passed, report.failures
