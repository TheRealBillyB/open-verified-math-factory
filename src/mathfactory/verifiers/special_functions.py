from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_value


def _legendre_polynomials(degree: int) -> list[sp.Expr]:
    x = sp.Symbol("x")
    polynomials = [sp.Integer(1), x]
    for order in range(1, degree):
        polynomials.append(
            sp.expand(
                ((2 * order + 1) * x * polynomials[order] - order * polynomials[order - 1])
                / (order + 1)
            )
        )
    return polynomials[: degree + 1]


@register_verifier
class LegendreExpansionVerifier(SpecVerifierBase):
    verifier_id = "msc33_legendre_expansion_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        a, b, degree = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"coefficients"}:
            raise CandidateParseError("candidate must contain coefficients")
        raw_coefficients = candidate["coefficients"]
        if not isinstance(raw_coefficients, list) or len(raw_coefficients) != degree + 1:
            raise CandidateParseError("coefficients must have length degree + 1")
        coefficients = [fraction_value(value, label="coefficient") for value in raw_coefficients]
        x = sp.Symbol("x")
        polynomials = _legendre_polynomials(degree)
        reconstructed = sp.expand(
            sum(
                sp.Rational(value.numerator, value.denominator) * polynomials[index]
                for index, value in enumerate(coefficients)
            )
        )
        expected = sp.expand((a * x + b) ** degree)
        if sp.expand(reconstructed - expected) != 0:
            raise CandidateParseError("Legendre expansion does not match the polynomial")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("legendre_recurrence_built", "expansion_reconstructed"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "legendre_expansion":
            raise CandidateParseError("unexpected task_type for Legendre verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        a = inputs.get("a")
        b = inputs.get("b")
        degree = inputs.get("degree")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
            raise CandidateParseError("a and b must be integers")
        if a == 0:
            raise CandidateParseError("a must be nonzero")
        if isinstance(degree, bool) or not isinstance(degree, int) or not 1 <= degree <= 12:
            raise CandidateParseError("degree must be from 1 to 12")
        return a, b, degree
