from __future__ import annotations

import json
from collections.abc import Iterable

import pytest

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory_rlvr import verify_answer, verify_answer_details

DEPTH_FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "msc11_linear_diophantine_family": (
        "msc11_linear_diophantine_v1",
        "msc11_linear_diophantine_word_v1",
        ("11A05",),
    ),
    "msc11_quadratic_residue_family": (
        "msc11_quadratic_residue_v1",
        "msc11_quadratic_residue_word_v1",
        ("11A15",),
    ),
    "msc11_arithmetic_functions_family": (
        "msc11_arithmetic_functions_v1",
        "msc11_arithmetic_functions_word_v1",
        ("11A25",),
    ),
    "msc11_pell_equation_family": (
        "msc11_pell_equation_v1",
        "msc11_pell_equation_word_v1",
        ("11D09",),
    ),
    "msc15_matrix_inverse_adjugate_family": (
        "msc15_matrix_inverse_adjugate_v1",
        "msc15_matrix_inverse_adjugate_word_v1",
        ("15A09",),
    ),
    "msc15_determinant_lu_family": (
        "msc15_determinant_lu_v1",
        "msc15_determinant_lu_word_v1",
        ("15A15",),
    ),
    "msc15_qr_cholesky_family": (
        "msc15_qr_cholesky_v1",
        "msc15_qr_cholesky_word_v1",
        ("15A23",),
    ),
    "msc15_quadratic_form_signature_family": (
        "msc15_quadratic_form_signature_v1",
        "msc15_quadratic_form_signature_word_v1",
        ("15A63",),
    ),
    "msc26_partial_fractions_family": (
        "msc26_partial_fractions_v1",
        "msc26_partial_fractions_word_v1",
        ("26A09",),
    ),
    "msc26_taylor_limit_family": (
        "msc26_taylor_limit_v1",
        "msc26_taylor_limit_word_v1",
        ("26A24",),
    ),
    "msc26_multiple_integral_family": (
        "msc26_multiple_integral_v1",
        "msc26_multiple_integral_word_v1",
        ("26B15",),
    ),
    "msc26_green_flux_family": (
        "msc26_green_flux_v1",
        "msc26_green_flux_word_v1",
        ("26B20",),
    ),
    "msc60_hypergeometric_bayes_family": (
        "msc60_hypergeometric_bayes_v1",
        "msc60_hypergeometric_bayes_word_v1",
        ("60C05",),
    ),
    "msc60_discrete_distribution_family": (
        "msc60_discrete_distribution_v1",
        "msc60_discrete_distribution_word_v1",
        ("60E05",),
    ),
    "msc62_ols_regression_family": (
        "msc62_ols_regression_v1",
        "msc62_ols_regression_word_v1",
        ("62J05",),
    ),
}


def _all_generator_ids() -> Iterable[str]:
    for symbolic, word, _ in DEPTH_FAMILIES.values():
        yield symbolic
        yield word


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch1_l3_contract_and_rlvr(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2026, seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert problem.solution_steps
    assert generator._render(problem.problem_spec) == problem.problem
    for step in problem.solution_steps:
        parsed = json.loads(step)
        assert isinstance(parsed, dict) and "step" in parsed

    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    assert "steps_verified" in result.checks

    l2 = verifier.verify(problem, problem.final_answer)
    assert l2.passed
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
    row = build_dataset_record(generated, result, split="train")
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
    assert details["verification_level"] == "L3_STEPS_SYMBOLIC"


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_depth_batch1_every_intermediate_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(77, seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(
            problem,
            problem.final_answer,
            corrupted,
        ).passed


@pytest.mark.parametrize("family,data", tuple(DEPTH_FAMILIES.items()))
def test_depth_batch1_framing_parity_and_split(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
    for index in range(3):
        seed = derive_seed(17, family, index)
        first = symbolic.generate(rng_for(seed), 5)
        second = word.generate(rng_for(seed), 5)
        assert first.problem_spec == second.problem_spec
        assert first.spec_hash == second.spec_hash
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem
        structure_hash = make_structure_hash(family, first.structure_key)
        assert structure_hash == make_structure_hash(family, second.structure_key)
        assert assigner.split_for(structure_hash) == assigner.split_for(
            make_structure_hash(family, second.structure_key)
        )


@pytest.mark.parametrize("family,data", tuple(DEPTH_FAMILIES.items()))
def test_depth_batch1_subbranch_codes(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    generator = create_generator(data[0])
    problem = generator.generate(rng_for(derive_seed(5, family, 0)), 3)
    assert set(problem.msc_codes) == set(data[2])


@pytest.mark.parametrize(
    "generator_id",
    tuple(data[0] for data in DEPTH_FAMILIES.values()),
)
def test_depth_batch1_high_difficulty_structure_capacity(generator_id: str) -> None:
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(812, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))


def test_depth_batch1_registry_counts() -> None:
    registered = set(generator_ids())
    assert len(registered) == 196
    assert set(_all_generator_ids()).issubset(registered)
    assert len({create_generator(gid).structure_family for gid in registered}) == 94
