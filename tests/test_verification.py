from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest
import sympy as sp

from mathfactory.models import RawProblem, VerificationLevel, VerificationResult
from mathfactory.registry import create_verifier
from mathfactory.verification import (
    CandidateParseError,
    parse_exact_int,
    parse_sympy_expression,
)


@pytest.mark.parametrize(
    "candidate",
    [
        "9**9**9",
        "9**99999999",
        "(x+1)**99999999",
        "999999!",
        "factorial(999999)",
        "exp(999999)",
        "[x for x in range(1000000)]",
        "x.__class__",
    ],
)
def test_parser_rejects_resource_exhaustion_and_unsafe_syntax(candidate: str) -> None:
    with pytest.raises(CandidateParseError):
        parse_sympy_expression(candidate)


def test_nested_exponentiation_value_budget() -> None:
    huge_literal = str(1 << 4095)
    with pytest.raises(CandidateParseError):
        parse_sympy_expression(f"((({huge_literal}**64)**64)**64)")
    with pytest.raises(CandidateParseError):
        parse_sympy_expression(f"{huge_literal}**64")


def test_unary_minus_and_literal_division_by_zero() -> None:
    assert parse_sympy_expression("Rational(-3, 2)") == sp.Rational(-3, 2)
    assert parse_sympy_expression("-3").is_Integer
    negative_power = parse_sympy_expression("x**(-2)")
    assert sp.simplify(negative_power - sp.Symbol("x") ** -2) == 0

    with pytest.raises(CandidateParseError, match="division by zero"):
        parse_sympy_expression("1/0")
    with pytest.raises(CandidateParseError, match="division by zero"):
        parse_sympy_expression("1/(2-2)")


def test_safe_candidate_parsers_reject_invalid_input() -> None:
    with pytest.raises(CandidateParseError):
        parse_exact_int("1.5")
    with pytest.raises(CandidateParseError):
        parse_sympy_expression('__import__("os").system("echo unsafe")')
    with pytest.raises(CandidateParseError):
        parse_sympy_expression("lambda: 1")


def test_linear_verifier_accepts_symbolic_matrix_answers() -> None:
    problem = RawProblem(
        problem=(
            "Solve A x = b over the rationals, where "
            "A = [[1,0],[0,1]] and b = [[-3],[2]]. "
            "Return x as a JSON column matrix."
        ),
        final_answer="[[-3],[2]]",
        answer_format="matrix",
        msc_codes=("15A06",),
        msc_primary="15A06",
        branch_name="linear_algebra",
        difficulty=1,
    )
    verifier = create_verifier("msc15_linear_system_verifier_v1")
    candidates = (
        "[[-3],[2]]",
        '[["-3"],["2"]]',
        '[["-6/2"],["1+1"]]',
        '[["Rational(-3, 1)"],["2"]]',
    )
    for candidate in candidates:
        result = verifier.verify(problem, candidate)
        assert result.passed, result.errors

    steps = (
        json.dumps(
            {"step": "determinant", "determinant": 1, "nonzero": True},
            sort_keys=True,
            separators=(",", ":"),
        ),
        json.dumps(
            {"step": "inverse_solution", "solution": [[-3], [2]]},
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    step_result = verifier.verify(problem, candidates[0], steps)
    assert step_result.passed, step_result.errors
    assert step_result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC


def test_linear_verifier_accepts_non_integer_rational_steps() -> None:
    problem = RawProblem(
        problem=(
            "Solve A x = b over the rationals, where "
            "A = [[2,0],[0,2]] and b = [[1],[1]]. "
            "Return x as a JSON column matrix."
        ),
        final_answer='[["1/2"],["1/2"]]',
        answer_format="matrix",
        msc_codes=("15A06",),
        msc_primary="15A06",
        branch_name="linear_algebra",
        difficulty=2,
        solution_steps=(
            json.dumps(
                {"step": "determinant", "determinant": 4, "nonzero": True},
                sort_keys=True,
                separators=(",", ":"),
            ),
            json.dumps(
                {
                    "step": "inverse_solution",
                    "solution": [["1/2"], ["1/2"]],
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
        ),
    )
    result = create_verifier("msc15_linear_system_verifier_v1").verify(
        problem,
        problem.final_answer,
        problem.solution_steps,
    )
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC


def test_linear_spec_verifier_ignores_prose() -> None:
    from mathfactory.registry import create_generator
    from mathfactory.seeding import rng_for

    problem = create_generator("msc15_linear_system_v1").generate(rng_for(123), 4)
    verifier = create_verifier("msc15_linear_system_verifier_v1")

    altered_prose = replace(problem, problem="unrelated prose with no template")
    prose_result = verifier.verify(
        altered_prose,
        problem.final_answer,
        problem.solution_steps,
    )
    assert prose_result.passed, prose_result.errors

    mutated_spec = copy.deepcopy(problem.problem_spec)
    assert mutated_spec is not None
    mutated_spec["inputs"]["b"][0][0] += 1
    mutated_problem = replace(
        problem,
        problem_spec=mutated_spec,
        spec_hash=None,
    )
    assert mutated_problem.spec_hash != problem.spec_hash
    spec_result = verifier.verify(
        mutated_problem,
        problem.final_answer,
        problem.solution_steps,
    )
    assert not spec_result.passed


def test_singular_linear_system_is_not_well_posed() -> None:
    problem = RawProblem(
        problem=(
            "Solve A x = b over the rationals, where "
            "A = [[1,2],[2,4]] and b = [[3],[6]]. "
            "Return x as a JSON column matrix."
        ),
        final_answer="[[1],[1]]",
        answer_format="matrix",
        msc_codes=("15A06",),
        msc_primary="15A06",
        branch_name="linear_algebra",
        difficulty=1,
    )
    result = create_verifier("msc15_linear_system_verifier_v1").verify(
        problem,
        problem.final_answer,
    )
    assert not result.passed
    assert "unique solution" in result.errors[0]


def test_l3_rejects_unvalidated_derivation_text() -> None:
    problem = RawProblem(
        problem=(
            "How many 4-element subsets can be chosen from a set with 6 elements? "
            "Return an exact integer."
        ),
        final_answer="15",
        answer_format="exact_int",
        msc_codes=("05A",),
        msc_primary="05",
        branch_name="combinatorics",
        difficulty=3,
        solution_steps=(
            "The number of k-element subsets of an n-element set is C(n, k) = n!/(k!(n-k)!).",
            "C(6, 4) = arbitrary unchecked text = 15",
        ),
    )
    result = create_verifier("msc05_combinations_verifier_v1").verify(
        problem,
        problem.final_answer,
        problem.solution_steps,
    )
    assert not result.passed
    assert "canonical JSON" in result.errors[0]


def test_verification_result_serializes() -> None:
    result = VerificationResult(
        passed=True,
        verifier_id="test_v1",
        verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
        checks=("answer_verified",),
    )
    assert result
    assert result.to_dict()["verification_level"] == "L2_ANSWER_SYMBOLIC"
