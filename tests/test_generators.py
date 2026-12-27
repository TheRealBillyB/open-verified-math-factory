from __future__ import annotations

import pytest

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


@pytest.mark.parametrize("generator_id", generator_ids())
def test_selftest_smoke(generator_id: str) -> None:
    from mathfactory.pipeline import run_selftest

    report = run_selftest(generator_id=generator_id, samples=25, master_seed=42)
    assert report.passed, report.failures
