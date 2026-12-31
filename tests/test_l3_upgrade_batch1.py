from __future__ import annotations

import json

import pytest

from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for

FAMILIES: dict[str, tuple[str, str]] = {
    "msc03_logic_sat_family": ("msc03_logic_sat_v1", "msc03_logic_sat_word_v1"),
    "msc05_60_random_walk_stationary_family": (
        "msc05_60_random_walk_stationary_v1",
        "msc05_60_random_walk_stationary_word_v1",
    ),
    "msc05_combinatorial_counting_family": (
        "msc05_combinatorial_counting_v1",
        "msc05_combinatorial_counting_word_v1",
    ),
    "msc06_divisibility_lattice_family": (
        "msc06_divisibility_lattice_v1",
        "msc06_divisibility_lattice_word_v1",
    ),
    "msc08_finite_magma_properties_family": (
        "msc08_finite_magma_properties_v1",
        "msc08_finite_magma_properties_word_v1",
    ),
    "msc11_crt_family": ("msc11_crt_v1", "msc11_crt_word_v1"),
    "msc12_finite_field_inverse_family": (
        "msc12_finite_field_inverse_v1",
        "msc12_finite_field_inverse_word_v1",
    ),
    "msc13_polynomial_roots_family": (
        "msc13_polynomial_roots_v1",
        "msc13_polynomial_roots_word_v1",
    ),
    "msc14_plane_curve_tangent_family": (
        "msc14_plane_curve_tangent_v1",
        "msc14_plane_curve_tangent_word_v1",
    ),
    "msc15_34_linear_ode_system_family": (
        "msc15_34_linear_ode_system_v1",
        "msc15_34_linear_ode_system_word_v1",
    ),
    "msc15_37_matrix_schur_stability_family": (
        "msc15_37_matrix_schur_stability_v1",
        "msc15_37_matrix_schur_stability_word_v1",
    ),
    "msc15_76_80_channel_heat_coefficients_family": (
        "msc15_76_80_channel_heat_coefficients_v1",
        "msc15_76_80_channel_heat_coefficients_word_v1",
    ),
    "msc15_81_quantum_measurement_family": (
        "msc15_81_quantum_measurement_v1",
        "msc15_81_quantum_measurement_word_v1",
    ),
    "msc15_93_controllability_family": (
        "msc15_93_controllability_v1",
        "msc15_93_controllability_word_v1",
    ),
    "msc16_polynomial_ring_division_family": (
        "msc16_polynomial_ring_division_v1",
        "msc16_polynomial_ring_division_word_v1",
    ),
    "msc16_ring_idempotents_family": (
        "msc16_ring_idempotents_v1",
        "msc16_ring_idempotents_word_v1",
    ),
    "msc17_lie_bracket_family": (
        "msc17_lie_bracket_v1",
        "msc17_lie_bracket_word_v1",
    ),
    "msc18_chain_complex_homology_family": (
        "msc18_chain_complex_homology_v1",
        "msc18_chain_complex_homology_word_v1",
    ),
    "msc20_permutation_order_family": (
        "msc20_permutation_order_v1",
        "msc20_permutation_order_word_v1",
    ),
    "msc26_42_fourier_linear_family": (
        "msc26_42_fourier_linear_v1",
        "msc26_42_fourier_linear_word_v1",
    ),
}

SPECIAL_VARIANTS = (
    "msc05_combinatorial_counting_error_detection_v1",
    "msc15_linear_system_inverse_v1",
    "msc16_polynomial_ring_division_error_detection_v1",
)

ALL_VARIANTS = (
    tuple(generator_id for pair in FAMILIES.values() for generator_id in pair) + SPECIAL_VARIANTS
)
assert len(ALL_VARIANTS) == 43


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_contract(generator_id: str, difficulty: int) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2040, seed_scope, difficulty)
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


@pytest.mark.parametrize("generator_id", SPECIAL_VARIANTS)
def test_l3_upgrade_special_framings_have_genuine_steps(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(2042, seed_scope, 0)), 7)
    assert problem.solution_steps
    step_names = {json.loads(step)["step"] for step in problem.solution_steps}
    assert "corrupted" not in step_names
    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    l2 = verifier.verify(problem, problem.final_answer)
    assert l2.passed
    assert l2.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC
