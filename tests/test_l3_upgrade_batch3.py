from __future__ import annotations

import json

import pytest

from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import (
    create_generator,
    create_verifier,
    generator_ids,
)
from mathfactory.seeding import derive_seed, rng_for

TARGET_FAMILIES = {
    "msc53_55_gauss_bonnet_family",
    "msc53_graph_gaussian_curvature_family",
    "msc54_interval_topology_family",
    "msc55_simplicial_complex_homology_family",
    "msc55_triangulated_surface_family",
    "msc60_62_bayes_posterior_family",
    "msc60_expectation_family",
    "msc65_newton_iteration_family",
    "msc68_circuit_equivalence_family",
    "msc70_normal_mode_frequencies_family",
    "msc74_stress_invariants_family",
    "msc76_channel_flow_profile_family",
    "msc78_vector_field_div_curl_family",
    "msc80_composite_conduction_family",
    "msc81_quantum_expectation_family",
    "msc83_lorentz_boost_family",
    "msc90_linear_program_family",
    "msc91_zero_sum_saddle_family",
    "msc92_population_equilibria_family",
    "msc94_hamming74_family",
    "msc94_linear_code_family",
}

ALL_VARIANTS = tuple(generator_ids())
assert len(ALL_VARIANTS) == 350

TARGET_VARIANTS = tuple(
    generator_id
    for generator_id in ALL_VARIANTS
    if create_generator(generator_id).structure_family in TARGET_FAMILIES
)
assert len(TARGET_VARIANTS) == 47

FRAMING_PAIRS = []
for family in sorted(TARGET_FAMILIES):
    members = [
        generator_id
        for generator_id in TARGET_VARIANTS
        if create_generator(generator_id).structure_family == family
        and "inverse" not in generator_id
        and "error_detection" not in generator_id
    ]
    assert len(members) == 2, (family, members)
    FRAMING_PAIRS.append((family, tuple(members)))

INVERSE_AND_ERROR_VARIANTS = tuple(
    generator_id
    for generator_id in TARGET_VARIANTS
    if "inverse" in generator_id or "error_detection" in generator_id
)
assert len(INVERSE_AND_ERROR_VARIANTS) == 5


def _problem(generator_id: str, difficulty: int):
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(3050, seed_scope, difficulty)
    return generator, generator.generate(rng_for(seed), difficulty)


@pytest.mark.parametrize("generator_id", TARGET_VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_batch3_contract(generator_id: str, difficulty: int) -> None:
    generator, problem = _problem(generator_id, difficulty)
    verifier = create_verifier(generator.verifier_id)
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
    empty_l2 = verifier.verify(problem, problem.final_answer, ())
    assert empty_l2.passed, empty_l2.errors
    assert empty_l2.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC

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


@pytest.mark.parametrize("family,pair", FRAMING_PAIRS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_batch3_framing_parity(
    family: str,
    pair: tuple[str, str],
    difficulty: int,
) -> None:
    symbolic = create_generator(pair[0])
    word = create_generator(pair[1])
    seed = derive_seed(3051, family, difficulty)
    first = symbolic.generate(rng_for(seed), difficulty)
    second = word.generate(rng_for(seed), difficulty)
    assert first.problem_spec == second.problem_spec
    assert first.spec_hash == second.spec_hash
    assert first.structure_key == second.structure_key
    assert first.final_answer == second.final_answer
    assert first.solution_steps == second.solution_steps
    assert first.problem != second.problem


@pytest.mark.parametrize("generator_id", INVERSE_AND_ERROR_VARIANTS)
def test_l3_upgrade_batch3_inverse_and_error_derivations(
    generator_id: str,
) -> None:
    generator, problem = _problem(generator_id, 10)
    assert problem.solution_steps
    step_names = [json.loads(step)["step"] for step in problem.solution_steps]
    if "inverse" in generator_id:
        assert any("recover" in name or "inverse" in name for name in step_names), step_names
    else:
        assert "identify_flaw" in step_names
        assert "verify_corrected_computation" in step_names
        assert step_names.count("check_intermediate") == 4


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
def test_entire_factory_l3_and_l2_fallback(generator_id: str) -> None:
    generator, problem = _problem(generator_id, 5)
    verifier = create_verifier(generator.verifier_id)
    assert problem.solution_steps
    for step in problem.solution_steps:
        parsed = json.loads(step)
        assert isinstance(parsed, dict) and "step" in parsed
    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    fallback = verifier.verify(problem, problem.final_answer, steps=None)
    assert fallback.passed, fallback.errors
    assert fallback.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC
