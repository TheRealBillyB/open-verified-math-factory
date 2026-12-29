from __future__ import annotations

import json
import math
from collections.abc import Iterable
from fractions import Fraction

import pytest

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory.verification import CandidateParseError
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
    assert len(registered) == 230
    assert set(_all_generator_ids()).issubset(registered)
    assert len({create_generator(gid).structure_family for gid in registered}) == 111


def _derive(verifier_id: str, spec: dict[str, object]) -> tuple[object, tuple[str, ...]]:
    return create_verifier(verifier_id).derive_solution(spec)


def test_lu_verifier_uses_nonsymmetric_row_orientation() -> None:
    answer, steps = _derive(
        "msc15_determinant_lu_verifier_v1",
        {
            "spec_version": 1,
            "task_type": "determinant_lu",
            "inputs": {"matrix": [[2, 3], [4, 5]]},
        },
    )
    assert answer == {
        "determinant": "-2",
        "L": [["1", "0"], ["2", "1"]],
        "U": [["2", "3"], ["0", "-1"]],
    }
    assert len(steps) == 3


@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_generated_lu_factors_reconstruct_input(difficulty: int) -> None:
    generator = create_generator("msc15_determinant_lu_v1")
    problem = generator.generate(
        rng_for(derive_seed(991, generator.seed_scope, difficulty)),
        difficulty,
    )
    matrix = problem.problem_spec["inputs"]["matrix"]
    answer = json.loads(problem.final_answer)
    lower = [[Fraction(value) for value in row] for row in answer["L"]]
    upper = [[Fraction(value) for value in row] for row in answer["U"]]
    size = len(matrix)
    for row in range(size):
        for column in range(size):
            reconstructed = sum(
                (lower[row][inner] * upper[inner][column] for inner in range(size)),
                Fraction(0),
            )
            assert reconstructed == matrix[row][column]
    determinant = Fraction(answer["determinant"])
    assert determinant == math.prod(upper[index][index] for index in range(size))


def test_partial_fraction_antiderivative_integrates_quotient() -> None:
    answer, _ = _derive(
        "msc26_partial_fractions_verifier_v1",
        {
            "spec_version": 1,
            "task_type": "partial_fractions",
            "inputs": {"numerator": [1, -2, 1], "roots": [1, 2]},
        },
    )
    assert answer["polynomial"] == [["1", [1]]]


@pytest.mark.parametrize("difficulty", (5, 6, 10))
def test_partial_fraction_antiderivative_has_exact_derivative(difficulty: int) -> None:
    generator = create_generator("msc26_partial_fractions_v1")
    problem = generator.generate(
        rng_for(derive_seed(712, generator.seed_scope, difficulty)),
        difficulty,
    )
    values = problem.problem_spec["inputs"]
    answer = json.loads(problem.final_answer)
    polynomial = answer["polynomial"]
    log_terms = answer["log_terms"]
    for x_value in (Fraction(3), Fraction(7, 2)):
        numerator = sum(
            coefficient * x_value**power for power, coefficient in enumerate(values["numerator"])
        )
        denominator = math.prod(x_value - root for root in values["roots"])
        if denominator == 0:
            continue
        expected = numerator / denominator
        polynomial_derivative = sum(
            (
                Fraction(coefficient) * power * x_value ** (power - 1)
                for coefficient, powers in polynomial
                for power in powers
                if power
            ),
            Fraction(0),
        )
        log_derivative = sum(
            (Fraction(coefficient) / (x_value - root) for coefficient, root in log_terms),
            Fraction(0),
        )
        assert polynomial_derivative + log_derivative == expected


def test_bayes_probabilities_stay_in_unit_interval() -> None:
    generator = create_generator("msc60_hypergeometric_bayes_v1")
    for difficulty in (1, 5, 10):
        for index in range(25):
            problem = generator.generate(
                rng_for(derive_seed(611, generator.seed_scope, index)),
                difficulty,
            )
            values = problem.problem_spec["inputs"]
            assert 0 <= Fraction(values["likelihood_h"]) <= 1
            assert 0 <= Fraction(values["likelihood_not_h"]) <= 1
            assert 0 < Fraction(values["prior"]) < 1


def test_discrete_distribution_uses_practical_counts_and_success_label() -> None:
    generator = create_generator("msc60_discrete_distribution_v1")
    for difficulty in (1, 3, 6, 8, 10):
        problem = generator.generate(
            rng_for(derive_seed(612, generator.seed_scope, difficulty)),
            difficulty,
        )
        values = problem.problem_spec["inputs"]
        assert Fraction(values["p"]).denominator <= 100
        if values["distribution"] == "binomial":
            assert 1 <= values["trials"] <= 25
            assert 0 <= values["count"] <= values["trials"]
        elif values["distribution"] == "geometric":
            assert 1 <= values["count"] <= 25
        else:
            assert 1 <= values["successes"] <= 25
            assert values["successes"] <= values["count"] <= 25
            assert "failures" not in values
        parameters_step = json.loads(problem.solution_steps[0])["value"]
        assert parameters_step == values
        if values["distribution"] == "negative_binomial":
            assert "successes" in parameters_step
            assert "failures" not in parameters_step


def test_bayes_verifier_rejects_probability_above_one() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc60_hypergeometric_bayes_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "hypergeometric_bayes",
                "inputs": {
                    "population": 10,
                    "successes": 4,
                    "draws": 3,
                    "observed": 1,
                    "prior": "1/2",
                    "likelihood_h": "2",
                    "likelihood_not_h": "1/3",
                },
            },
        )


def test_word_bayes_prompt_states_sampling_and_independence() -> None:
    generator = create_generator("msc60_hypergeometric_bayes_word_v1")
    problem = generator.generate(rng_for(derive_seed(3, generator.seed_scope, 0)), 3)
    assert "without replacement" in problem.problem
    assert "independent" in problem.problem.lower()


def test_unsolvable_diophantine_preserves_gcd() -> None:
    answer, steps = _derive(
        "msc11_linear_diophantine_verifier_v1",
        {
            "spec_version": 1,
            "task_type": "linear_diophantine",
            "inputs": {"a": 2, "b": 4, "c": 1},
        },
    )
    assert answer == {
        "solvable": False,
        "gcd": 2,
        "x0": 0,
        "y0": 0,
        "step_x": 0,
        "step_y": 0,
    }
    assert json.loads(steps[0])["value"] == 2


def test_quadratic_form_prompts_define_canonical_diagonal_algorithm() -> None:
    for generator_id in (
        "msc15_quadratic_form_signature_v1",
        "msc15_quadratic_form_signature_word_v1",
    ):
        generator = create_generator(generator_id)
        problem = generator.generate(rng_for(derive_seed(8, generator.seed_scope, 0)), 10)
        prompt = problem.problem
        assert "canonical" in prompt
        assert "first later row/column" in prompt
        assert "A_kp" in prompt
        assert "[[1,1],[1,-1]]" in prompt


@pytest.mark.parametrize(
    "matrix,expected",
    (
        ([[1, 0], [0, 0]], "positive_semidefinite"),
        ([[-1, 0], [0, 0]], "negative_semidefinite"),
        ([[0, 0], [0, 0]], "zero"),
    ),
)
def test_quadratic_form_verifier_supports_singular_classes(
    matrix: list[list[int]],
    expected: str,
) -> None:
    answer, _ = _derive(
        "msc15_quadratic_form_signature_verifier_v1",
        {
            "spec_version": 1,
            "task_type": "quadratic_form_signature",
            "inputs": {"matrix": matrix},
        },
    )
    assert answer["definiteness"] == expected
    expected_zero = 1 if expected != "zero" else 2
    assert answer["inertia"][2] == expected_zero


def test_matrix_inverse_verifier_rejects_noninteger_entries() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc15_matrix_inverse_adjugate_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "matrix_inverse_adjugate",
                "inputs": {"matrix": [["1/2", 0], [0, 3]]},
            },
        )


@pytest.mark.parametrize("numerator,denominator", (([0], [0, 1]), ([0, 1], [0])))
def test_limit_verifier_rejects_zero_polynomial(
    numerator: list[int],
    denominator: list[int],
) -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc26_taylor_limit_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "taylor_limit",
                "inputs": {
                    "mode": "limit",
                    "numerator": numerator,
                    "denominator": denominator,
                    "x0": 0,
                },
            },
        )


def test_jacobi_verifier_requires_composite_modulus() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc11_quadratic_residue_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "quadratic_residue",
                "inputs": {"mode": "jacobi", "modulus": 5, "value": 2},
            },
        )


@pytest.mark.parametrize("bad_divisor", (True, 1.0))
def test_arithmetic_verifier_requires_integer_divisor_entries(
    bad_divisor: object,
) -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc11_arithmetic_functions_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "arithmetic_functions",
                "inputs": {"n": 1, "divisor_sums": [[bad_divisor, 1]]},
            },
        )


def test_legendre_zero_is_not_called_a_unit_quadratic_residue() -> None:
    answer, _ = _derive(
        "msc11_quadratic_residue_verifier_v1",
        {
            "spec_version": 1,
            "task_type": "quadratic_residue",
            "inputs": {"mode": "legendre", "modulus": 5, "value": 5},
        },
    )
    assert answer["jacobi"] == 0
    assert answer["roots"] == [0]
    assert answer["is_residue"] is False


def test_composite_residue_output_uses_explicit_placeholders() -> None:
    answer, _ = _derive(
        "msc11_quadratic_residue_verifier_v1",
        {
            "spec_version": 1,
            "task_type": "quadratic_residue",
            "inputs": {"mode": "jacobi", "modulus": 9, "value": 0},
        },
    )
    assert answer["is_residue"] is False
    assert answer["roots"] == []
    generator = create_generator("msc11_quadratic_residue_v1")
    problem = generator.generate(rng_for(derive_seed(4, generator.seed_scope, 0)), 6)
    assert "placeholder" in problem.problem.lower()


def test_probability_and_residue_verifiers_bound_large_inputs() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc60_hypergeometric_bayes_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "hypergeometric_bayes",
                "inputs": {
                    "population": 1_000_000_000,
                    "successes": 4,
                    "draws": 3,
                    "observed": 1,
                    "prior": "1/2",
                    "likelihood_h": "1/2",
                    "likelihood_not_h": "1/3",
                },
            },
        )
    with pytest.raises(CandidateParseError):
        _derive(
            "msc60_discrete_distribution_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "discrete_distribution",
                "inputs": {
                    "distribution": "binomial",
                    "p": "1/2",
                    "trials": 1_000_000_000,
                    "count": 0,
                },
            },
        )
    with pytest.raises(CandidateParseError):
        _derive(
            "msc11_quadratic_residue_verifier_v1",
            {
                "spec_version": 1,
                "task_type": "quadratic_residue",
                "inputs": {
                    "mode": "legendre",
                    "modulus": 1_000_000_000,
                    "value": 2,
                },
            },
        )
