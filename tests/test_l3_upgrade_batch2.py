from __future__ import annotations

import json

import pytest

from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for

FAMILIES: dict[str, tuple[str, str]] = {
    "msc26_49_70_forced_oscillator_action_family": (
        "msc26_49_70_forced_oscillator_action_v1",
        "msc26_49_70_forced_oscillator_action_word_v1",
    ),
    "msc26_90_quadratic_constraint_family": (
        "msc26_90_quadratic_constraint_v1",
        "msc26_90_quadratic_constraint_word_v1",
    ),
    "msc28_60_step_density_probability_family": (
        "msc28_60_step_density_probability_v1",
        "msc28_60_step_density_probability_word_v1",
    ),
    "msc28_interval_union_measure_family": (
        "msc28_interval_union_measure_v1",
        "msc28_interval_union_measure_word_v1",
    ),
    "msc30_42_residue_trig_integral_family": (
        "msc30_42_residue_trig_integral_v1",
        "msc30_42_residue_trig_integral_word_v1",
    ),
    "msc30_complex_residue_family": (
        "msc30_complex_residue_v1",
        "msc30_complex_residue_word_v1",
    ),
    "msc33_46_legendre_projection_family": (
        "msc33_46_legendre_projection_v1",
        "msc33_46_legendre_projection_word_v1",
    ),
    "msc33_legendre_expansion_family": (
        "msc33_legendre_expansion_v1",
        "msc33_legendre_expansion_word_v1",
    ),
    "msc34_44_laplace_ode_family": (
        "msc34_44_laplace_ode_v1",
        "msc34_44_laplace_ode_word_v1",
    ),
    "msc34_linear_ode_family": (
        "msc34_linear_ode_v1",
        "msc34_linear_ode_word_v1",
    ),
    "msc35_heat_mode_family": (
        "msc35_heat_mode_v1",
        "msc35_heat_mode_word_v1",
    ),
    "msc37_polynomial_fixed_points_family": (
        "msc37_polynomial_fixed_points_v1",
        "msc37_polynomial_fixed_points_word_v1",
    ),
    "msc39_linear_recurrence_closed_form_family": (
        "msc39_linear_recurrence_closed_form_v1",
        "msc39_linear_recurrence_closed_form_word_v1",
    ),
    "msc40_rational_series_sum_family": (
        "msc40_rational_series_sum_v1",
        "msc40_rational_series_sum_word_v1",
    ),
    "msc44_laplace_transform_family": (
        "msc44_laplace_transform_v1",
        "msc44_laplace_transform_word_v1",
    ),
    "msc45_fredholm_separable_family": (
        "msc45_fredholm_separable_v1",
        "msc45_fredholm_separable_word_v1",
    ),
    "msc46_gram_schmidt_polynomial_family": (
        "msc46_gram_schmidt_polynomial_v1",
        "msc46_gram_schmidt_polynomial_word_v1",
    ),
    "msc47_rayleigh_quotient_family": (
        "msc47_rayleigh_quotient_v1",
        "msc47_rayleigh_quotient_word_v1",
    ),
    "msc49_euler_lagrange_extremal_family": (
        "msc49_euler_lagrange_extremal_v1",
        "msc49_euler_lagrange_extremal_word_v1",
    ),
    "msc51_triangle_area_family": (
        "msc51_triangle_area_v1",
        "msc51_triangle_area_word_v1",
    ),
    "msc52_convex_hull_area_family": (
        "msc52_convex_hull_area_v1",
        "msc52_convex_hull_area_word_v1",
    ),
}

ALL_VARIANTS = tuple(generator_id for pair in FAMILIES.values() for generator_id in pair)
assert len(ALL_VARIANTS) == 42


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_batch2_contract(generator_id: str, difficulty: int) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2050, seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)
    assert problem.solution_steps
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
def test_l3_upgrade_batch2_framing_parity(
    family: str,
    pair: tuple[str, str],
    difficulty: int,
) -> None:
    symbolic = create_generator(pair[0])
    word = create_generator(pair[1])
    seed = derive_seed(2051, family, difficulty)
    first = symbolic.generate(rng_for(seed), difficulty)
    second = word.generate(rng_for(seed), difficulty)
    assert first.problem_spec == second.problem_spec
    assert first.spec_hash == second.spec_hash
    assert first.structure_key == second.structure_key
    assert first.final_answer == second.final_answer
    assert first.solution_steps == second.solution_steps
    assert first.problem != second.problem
