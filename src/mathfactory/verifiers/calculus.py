from __future__ import annotations

from collections.abc import Sequence

import sympy as sp

from ..models import RawProblem, VerificationLevel, VerificationResult
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    candidate_answer_sha256,
    expressions_equivalent,
    parse_sympy_expression,
    problem_fingerprint,
    steps_fingerprint,
)

_PROBLEM_PREFIX = "Differentiate f(x) = "
_PROBLEM_SUFFIX = " with respect to x."
_STEP_PREFIX = "Differentiate term by term: f'(x) = "


@register_verifier
class PolynomialDerivativeVerifier:
    verifier_id = "msc26_polynomial_derivative_verifier_v1"

    def verify(
        self,
        problem: RawProblem,
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        checks: list[str] = []
        try:
            expression = self._parse_problem(problem.problem)
            x = sp.Symbol("x")
            expected = sp.diff(expression, x)
            checks.append("problem_well_posed")

            candidate = parse_sympy_expression(candidate_answer)
            if not expressions_equivalent(candidate, expected):
                raise CandidateParseError("candidate is not the exact derivative")
            checks.append("answer_verified")

            if steps:
                self._verify_steps(steps, expression, expected)
                checks.append("steps_verified")
                level = VerificationLevel.L3_STEPS_SYMBOLIC
            else:
                level = VerificationLevel.L2_ANSWER_SYMBOLIC
            return VerificationResult(
                passed=True,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
                verification_level=level,
                checks=tuple(checks),
            )
        except (CandidateParseError, ValueError, TypeError) as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(str(exc),),
            )
        except Exception as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(f"verifier error: {type(exc).__name__}: {exc}",),
            )

    @staticmethod
    def _parse_problem(problem_text: str) -> sp.Expr:
        if not problem_text.startswith(_PROBLEM_PREFIX) or not problem_text.endswith(
            _PROBLEM_SUFFIX
        ):
            raise CandidateParseError("unrecognized derivative problem format")
        expression_text = problem_text[len(_PROBLEM_PREFIX) : -len(_PROBLEM_SUFFIX)]
        return parse_sympy_expression(expression_text)

    @staticmethod
    def _verify_steps(
        steps: Sequence[str],
        expression: sp.Expr,
        expected: sp.Expr,
    ) -> None:
        if len(steps) != 2:
            raise CandidateParseError("expected exactly two verified derivation steps")
        if not steps[0].startswith("f(x) = "):
            raise CandidateParseError("malformed function restatement step")
        restated = parse_sympy_expression(steps[0].removeprefix("f(x) = "))
        if not expressions_equivalent(restated, expression):
            raise CandidateParseError("function restatement changes the problem")

        if not steps[1].startswith(_STEP_PREFIX):
            raise CandidateParseError("malformed differentiation step")
        stated_derivative = parse_sympy_expression(steps[1][len(_STEP_PREFIX) :])
        if not expressions_equivalent(stated_derivative, expected):
            raise CandidateParseError("incorrect derivative in derivation steps")
