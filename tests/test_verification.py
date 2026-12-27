from __future__ import annotations

import pytest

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


def test_safe_candidate_parsers_reject_invalid_input() -> None:
    with pytest.raises(CandidateParseError):
        parse_exact_int("1.5")
    with pytest.raises(CandidateParseError):
        parse_sympy_expression('__import__("os").system("echo unsafe")')
    with pytest.raises(CandidateParseError):
        parse_sympy_expression("lambda: 1")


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
    assert "malformed" in result.errors[0]


def test_verification_result_serializes() -> None:
    result = VerificationResult(
        passed=True,
        verifier_id="test_v1",
        verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
        checks=("answer_verified",),
    )
    assert result
    assert result.to_dict()["verification_level"] == "L2_ANSWER_SYMBOLIC"
