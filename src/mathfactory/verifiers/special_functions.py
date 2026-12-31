from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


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


def _exact_rational_text(value: sp.Expr) -> str:
    if not isinstance(value, sp.Rational):
        raise TypeError("expected an exact rational value")
    return fraction_text(Fraction(int(value.p), int(value.q)))


def _integrate_polynomial_on_unit_interval(polynomial: sp.Poly) -> sp.Rational:
    total = sp.Rational(0)
    for powers, coefficient in polynomial.terms():
        power = powers[0]
        if power % 2 == 0:
            total += coefficient * sp.Rational(2, power + 1)
    return total


@register_verifier
class LegendreExpansionVerifier(SpecVerifierBase):
    verifier_id = "msc33_legendre_expansion_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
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
        expected_polynomial = sp.Poly(expected, x)
        if sp.expand(reconstructed - expected) != 0:
            raise CandidateParseError("Legendre expansion does not match the polynomial")
        basis = []
        for polynomial in polynomials:
            coefficients_in_x = sp.Poly(polynomial, x)
            basis.append(
                [
                    _exact_rational_text(coefficients_in_x.nth(power))
                    for power in range(coefficients_in_x.degree() + 1)
                ]
            )
        projections = []
        expected_coefficients = []
        for order, polynomial in enumerate(polynomials):
            moment = _integrate_polynomial_on_unit_interval(
                expected_polynomial * sp.Poly(polynomial, x)
            )
            norm = sp.Rational(2, 2 * order + 1)
            coefficient = sp.simplify(moment / norm)
            expected_coefficients.append(_exact_rational_text(coefficient))
            projections.append(
                {
                    "order": order,
                    "moment": _exact_rational_text(moment),
                    "norm": _exact_rational_text(norm),
                    "coefficient": _exact_rational_text(coefficient),
                }
            )
        if [fraction_text(value) for value in coefficients] != expected_coefficients:
            raise CandidateParseError("candidate coefficients do not match orthogonality")
        expected_steps = (
            step_text("legendre_recurrence", basis=basis),
            step_text("orthogonality", projections=projections),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("legendre_recurrence_built", "expansion_reconstructed", *step_checks),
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
