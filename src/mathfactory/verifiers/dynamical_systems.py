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


def _polynomial_text(coefficients: list[int], variable: str = "x") -> str:
    terms = []
    for power, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        magnitude = abs(coefficient)
        if power == 0:
            body = str(magnitude)
        elif power == 1:
            body = variable if magnitude == 1 else f"{magnitude}*{variable}"
        else:
            base = f"{variable}**{power}"
            body = base if magnitude == 1 else f"{magnitude}*{base}"
        terms.append(body if coefficient > 0 else f"-{body}")
    if not terms:
        return "0"
    rendered = terms[0]
    for term in terms[1:]:
        if term.startswith("-"):
            rendered += f" - {term[1:]}"
        else:
            rendered += f" + {term}"
    return rendered


def _classify(value: Fraction) -> str:
    if abs(value) < 1:
        return "attracting"
    if abs(value) > 1:
        return "repelling"
    return "neutral"


def _sympy_fraction_text(value: object) -> str:
    exact = sp.Rational(value)
    return fraction_text(Fraction(int(exact.p), int(exact.q)))


@register_verifier
class PolynomialFixedPointsVerifier(SpecVerifierBase):
    verifier_id = "msc37_polynomial_fixed_points_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        coefficients = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "fixed_points",
            "stability",
        }:
            raise CandidateParseError("candidate must contain fixed_points and stability")
        raw_points = candidate["fixed_points"]
        stability = candidate["stability"]
        if (
            not isinstance(raw_points, list)
            or not isinstance(stability, list)
            or len(raw_points) != len(stability)
        ):
            raise CandidateParseError("fixed_points and stability must be equal-length lists")
        points = [fraction_value(value, label="fixed point") for value in raw_points]
        if any(not isinstance(value, str) for value in stability):
            raise CandidateParseError("stability entries must be strings")
        if points != sorted(points) or len(set(points)) != len(points):
            raise CandidateParseError("fixed points must be distinct and increasing")

        x = sp.Symbol("x")
        polynomial = sum(coefficient * x**power for power, coefficient in enumerate(coefficients))
        fixed_polynomial = sp.Poly(sp.expand(polynomial - x), x)
        roots = sp.roots(fixed_polynomial, x)
        if sum(roots.values()) != fixed_polynomial.degree():
            raise CandidateParseError("fixed-point polynomial has non-rational roots")
        expected_points = []
        for root, multiplicity in roots.items():
            if multiplicity != 1 or not root.is_Rational:
                raise CandidateParseError("fixed points must be simple rational roots")
            expected_points.append(Fraction(int(root.p), int(root.q)))
        expected_points.sort()
        if points != expected_points:
            raise CandidateParseError("candidate does not list all fixed points")
        derivative = sp.diff(polynomial, x)
        expected_stability = [
            _classify(
                Fraction(
                    sp.Rational(derivative.subs(x, sp.Rational(point.numerator, point.denominator)))
                )
            )
            for point in expected_points
        ]
        if stability != expected_stability:
            raise CandidateParseError("candidate has incorrect stability classifications")
        derivative_coefficients = [
            int(sp.expand(derivative).coeff(x, power))
            for power in range(sp.Poly(derivative, x).degree() + 1)
        ]
        expected_steps = (
            step_text(
                "polynomial_and_derivative",
                polynomial=_polynomial_text(coefficients),
                derivative=_polynomial_text(derivative_coefficients),
            ),
            step_text(
                "fixed_points",
                points=[fraction_text(point) for point in expected_points],
            ),
            step_text(
                "stability_classification",
                derivative_values=[
                    _sympy_fraction_text(
                        derivative.subs(
                            x,
                            sp.Rational(point.numerator, point.denominator),
                        )
                    )
                    for point in expected_points
                ],
                stability=expected_stability,
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("fixed_point_roots_verified", "stability_classified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "polynomial_fixed_points":
            raise CandidateParseError("unexpected task_type for dynamics verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        coefficients = inputs.get("coefficients")
        if (
            not isinstance(coefficients, list)
            or not 2 <= len(coefficients) <= 7
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not -1_000_000 <= value <= 1_000_000
                for value in coefficients
            )
            or coefficients[-1] == 0
        ):
            raise CandidateParseError("coefficients must define a degree 1..6 polynomial")
        return list(coefficients)
