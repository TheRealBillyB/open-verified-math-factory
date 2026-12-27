from __future__ import annotations

from collections.abc import Iterable

import pytest

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory_rlvr import verify_answer, verify_answer_details

WAVE1_FAMILIES: dict[str, tuple[str, str]] = {
    "msc03_logic_sat_family": ("msc03_logic_sat_v1", "msc03_logic_sat_word_v1"),
    "msc05_combinations_family": (
        "msc05_combinations_v1",
        "msc05_combinations_word_v1",
    ),
    "msc11_crt_family": ("msc11_crt_v1", "msc11_crt_word_v1"),
    "msc13_polynomial_roots_family": (
        "msc13_polynomial_roots_v1",
        "msc13_polynomial_roots_word_v1",
    ),
    "msc26_polynomial_derivative_family": (
        "msc26_polynomial_derivative_v1",
        "msc26_polynomial_derivative_word_v1",
    ),
    "msc34_linear_ode_family": ("msc34_linear_ode_v1", "msc34_linear_ode_word_v1"),
    "msc60_expectation_family": (
        "msc60_expectation_v1",
        "msc60_expectation_word_v1",
    ),
    "msc90_linear_program_family": (
        "msc90_linear_program_v1",
        "msc90_linear_program_word_v1",
    ),
    "msc15_34_linear_ode_system_family": (
        "msc15_34_linear_ode_system_v1",
        "msc15_34_linear_ode_system_word_v1",
    ),
    "msc05_60_random_walk_stationary_family": (
        "msc05_60_random_walk_stationary_v1",
        "msc05_60_random_walk_stationary_word_v1",
    ),
    "msc26_90_quadratic_constraint_family": (
        "msc26_90_quadratic_constraint_v1",
        "msc26_90_quadratic_constraint_word_v1",
    ),
}

CROSS_BRANCH_FAMILIES = {
    "msc15_34_linear_ode_system_family",
    "msc05_60_random_walk_stationary_family",
    "msc26_90_quadratic_constraint_family",
}


def _all_generator_ids() -> Iterable[str]:
    for pair in WAVE1_FAMILIES.values():
        yield from pair


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_wave1_generator_has_spec_and_family_contract(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None)
    assert seed_scope is not None
    assert generator.structure_family in WAVE1_FAMILIES
    seed = derive_seed(2026, seed_scope, 3)
    problem = generator.generate(rng_for(seed), 5)
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert generator._render(problem.problem_spec) == problem.problem


@pytest.mark.parametrize("family,generator_pair", tuple(WAVE1_FAMILIES.items()))
def test_wave1_framings_share_spec_structure_and_split(
    family: str,
    generator_pair: tuple[str, str],
) -> None:
    symbolic = create_generator(generator_pair[0])
    word = create_generator(generator_pair[1])
    assert symbolic.structure_family == family
    assert word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family

    assigner = SplitAssigner()
    for index in range(5):
        seed = derive_seed(17, family, index)
        first = symbolic.generate(rng_for(seed), 4)
        second = word.generate(rng_for(seed), 4)
        assert first.problem_spec == second.problem_spec
        assert first.spec_hash == second.spec_hash
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem
        first_hash = make_structure_hash(family, first.structure_key)
        second_hash = make_structure_hash(family, second.structure_key)
        assert first_hash == second_hash
        assert assigner.split_for(first_hash) == assigner.split_for(second_hash)


@pytest.mark.parametrize(
    "generator_id",
    ["msc13_polynomial_roots_v1", "msc13_polynomial_roots_word_v1"],
)
def test_polynomial_roots_prompt_is_expanded(generator_id: str) -> None:
    import sympy as sp

    from mathfactory.verification import parse_sympy_expression

    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(7, seed_scope, 1)), 6)
    expression = str(problem.problem_spec["inputs"]["expression"])
    assert expression == sp.sstr(sp.expand(parse_sympy_expression(expression)))
    assert "(x -" not in expression
    assert "(x +" not in expression
    assert "(x -" not in problem.problem
    assert "(x +" not in problem.problem


def test_projection_normalization_helpers() -> None:
    from mathfactory.generators.bridges import quadratic_constraint_structure_key
    from mathfactory.generators.optimization import linear_program_structure_key
    from mathfactory.generators.probability import expectation_structure_key

    assert expectation_structure_key([[1, 2], [2, 4]]) == expectation_structure_key(
        [[1, 1], [2, 2]]
    )
    assert expectation_structure_key([[1, 2], [2, 4]]) == expectation_structure_key(
        [[2, 4], [1, 2]]
    )
    assert linear_program_structure_key(2, 4, 6, 2, 4) == (
        linear_program_structure_key(1, 2, 3, 1, 2)
    )
    assert linear_program_structure_key(2, 4, 6, 4, 8) == (
        linear_program_structure_key(1, 2, 3, 1, 2)
    )
    assert quadratic_constraint_structure_key(1, 2, 4, 6, 8) == (
        quadratic_constraint_structure_key(1, 2, 2, 3, 4)
    )


@pytest.mark.parametrize(
    "generator_id",
    [
        "msc26_90_quadratic_constraint_v1",
        "msc26_90_quadratic_constraint_word_v1",
    ],
)
def test_quadratic_constraint_prompt_states_sign_convention(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(4, seed_scope, 2)), 5)
    assert problem.problem_spec["convention"] == "L = f + lambda*(c*x + d*y - e)"
    assert "L = f + lambda*(c*x + d*y - e)" in problem.problem
    assert "+ -" not in problem.problem
    assert "- (" not in problem.problem


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_wave1_verification_and_rlvr_round_trip(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(99, seed_scope, 2)
    problem = generator.generate(rng_for(seed), 5)
    verification = verifier.verify(
        problem,
        problem.final_answer,
        problem.solution_steps,
    )
    assert verification.passed, verification.errors
    expected_level = (
        VerificationLevel.L3_STEPS_SYMBOLIC
        if problem.solution_steps
        else VerificationLevel.L2_ANSWER_SYMBOLIC
    )
    assert verification.verification_level is expected_level

    mutant = _mutated_candidate(problem)
    assert not verifier.verify(problem, mutant).passed
    assert not verifier.verify(problem, problem.final_answer, ("bogus step",)).passed

    generated = GeneratedProblem(
        problem=problem,
        generator_id=generator_id,
        verifier_id=generator.verifier_id,
        seed=seed,
        structure_hash=make_structure_hash(
            problem.structure_family or generator_id,
            problem.structure_key,
        ),
    )
    row = build_dataset_record(generated, verification, split="train")
    assert verify_answer(row.to_dict(), row.final_answer)
    assert verify_answer(
        row.to_dict(),
        row.final_answer,
        steps=row.solution_steps,
    )
    details = verify_answer_details(
        row.to_dict(),
        row.final_answer,
        steps=row.solution_steps,
    )
    assert details["verification_level"] == expected_level.value
    assert not verify_answer(row.to_dict(), row.final_answer, steps=("bogus step",))


@pytest.mark.parametrize("family", tuple(CROSS_BRANCH_FAMILIES))
def test_wave1_bridge_families_are_cross_branch(family: str) -> None:
    generator = create_generator(WAVE1_FAMILIES[family][0])
    seed = derive_seed(5, family, 0)
    problem = generator.generate(rng_for(seed), 3)
    assert len({code[:2] for code in problem.msc_codes}) >= 2


def test_wave1_registry_contains_all_batch1_generators() -> None:
    registered = set(generator_ids())
    assert set(_all_generator_ids()).issubset(registered)
