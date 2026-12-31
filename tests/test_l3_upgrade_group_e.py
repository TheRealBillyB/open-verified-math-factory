from __future__ import annotations

import json

import pytest

from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for

FAMILIES: dict[str, tuple[str, str]] = {
    "msc13_polynomial_roots_family": (
        "msc13_polynomial_roots_v1",
        "msc13_polynomial_roots_word_v1",
    ),
    "msc14_plane_curve_tangent_family": (
        "msc14_plane_curve_tangent_v1",
        "msc14_plane_curve_tangent_word_v1",
    ),
    "msc15_93_controllability_family": (
        "msc15_93_controllability_v1",
        "msc15_93_controllability_word_v1",
    ),
    "msc26_42_fourier_linear_family": (
        "msc26_42_fourier_linear_v1",
        "msc26_42_fourier_linear_word_v1",
    ),
}

EXPECTED_STEPS = {
    "msc13_polynomial_roots_family": (
        "polynomial_factorization",
        "root_substitution",
    ),
    "msc14_plane_curve_tangent_family": (
        "tangent_gradient",
        "tangent_line_evaluation",
    ),
    "msc15_93_controllability_family": (
        "controllability_matrix",
        "controllability_gramian",
        "controllability_rank",
    ),
    "msc26_42_fourier_linear_family": (
        "fourier_term_moments",
        "fourier_linear_combination",
    ),
}

ALL_VARIANTS = tuple(generator_id for pair in FAMILIES.values() for generator_id in pair)


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_contract(generator_id: str, difficulty: int) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2040, seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)

    assert problem.solution_steps
    step_names = tuple(json.loads(step)["step"] for step in problem.solution_steps)
    assert step_names == EXPECTED_STEPS[generator.structure_family]
    for step in problem.solution_steps:
        parsed = json.loads(step)
        assert isinstance(parsed, dict) and "step" in parsed

    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    assert "steps_verified" in result.checks

    l2 = verifier.verify(problem, problem.final_answer)
    assert l2.passed, l2.errors
    assert l2.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC

    assert not verifier.verify(
        problem,
        _mutated_candidate(problem),
        problem.solution_steps,
    ).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        (*problem.solution_steps, "extra unverified step"),
    ).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        tuple(reversed(problem.solution_steps)),
    ).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        problem.solution_steps[:-1],
    ).passed
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,pair", tuple(FAMILIES.items()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_framing_parity(
    family: str,
    pair: tuple[str, str],
    difficulty: int,
) -> None:
    symbolic = create_generator(pair[0])
    word = create_generator(pair[1])
    seed = derive_seed(2041, family, difficulty)
    first = symbolic.generate(rng_for(seed), difficulty)
    second = word.generate(rng_for(seed), difficulty)
    assert first.problem_spec == second.problem_spec
    assert first.spec_hash == second.spec_hash
    assert first.structure_key == second.structure_key
    assert first.final_answer == second.final_answer
    assert first.solution_steps == second.solution_steps
    assert first.problem != second.problem
