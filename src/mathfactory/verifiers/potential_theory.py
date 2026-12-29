from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text

Polynomial = dict[tuple[int, int], Fraction]


def _combine(terms: Polynomial) -> Polynomial:
    return {powers: coefficient for powers, coefficient in sorted(terms.items()) if coefficient}


def _add(first: Polynomial, second: Polynomial) -> Polynomial:
    result = dict(first)
    for powers, coefficient in second.items():
        result[powers] = result.get(powers, Fraction(0)) + coefficient
    return _combine(result)


def _scale(polynomial: Polynomial, factor: Fraction) -> Polynomial:
    return _combine({powers: coefficient * factor for powers, coefficient in polynomial.items()})


def _derivative(polynomial: Polynomial, variable: int) -> Polynomial:
    result: Polynomial = {}
    for (x_power, y_power), coefficient in polynomial.items():
        power = x_power if variable == 0 else y_power
        if power == 0:
            continue
        powers = (x_power - 1, y_power) if variable == 0 else (x_power, y_power - 1)
        result[powers] = coefficient * power
    return _combine(result)


def _integrate(polynomial: Polynomial, variable: int) -> Polynomial:
    result: Polynomial = {}
    for (x_power, y_power), coefficient in polynomial.items():
        if variable == 0:
            powers = (x_power + 1, y_power)
            result[powers] = coefficient / (x_power + 1)
        else:
            powers = (x_power, y_power + 1)
            result[powers] = coefficient / (y_power + 1)
    return _combine(result)


def _evaluate(polynomial: Polynomial, x_value: int, y_value: int) -> Fraction:
    return sum(
        (
            coefficient * x_value**x_power * y_value**y_power
            for (x_power, y_power), coefficient in polynomial.items()
        ),
        Fraction(0),
    )


def _terms_text(polynomial: Polynomial) -> list[list[object]]:
    return [
        [fraction_text(coefficient), [x_power, y_power]]
        for (x_power, y_power), coefficient in sorted(polynomial.items())
    ]


def _parse_terms(value: object) -> Polynomial:
    if not isinstance(value, list) or len(value) > 200:
        raise CandidateParseError("polynomial terms must be a bounded list")
    result: Polynomial = {}
    for term in value:
        if (
            not isinstance(term, list)
            or len(term) != 2
            or isinstance(term[0], bool)
            or not isinstance(term[0], int)
            or not isinstance(term[1], list)
            or len(term[1]) != 2
            or any(
                isinstance(power, bool) or not isinstance(power, int) or power < 0
                for power in term[1]
            )
        ):
            raise CandidateParseError("invalid polynomial term")
        powers = (term[1][0], term[1][1])
        result[powers] = result.get(powers, Fraction(0)) + term[0]
    return _combine(result)


@register_verifier
class HarmonicPolynomialVerifier(L3SpecVerifierBase):
    verifier_id = "msc31_harmonic_polynomial_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "harmonic_polynomial":
            raise CandidateParseError("unexpected task_type for potential verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        points = inputs.get("points")
        if (
            not isinstance(points, list)
            or not 1 <= len(points) <= 8
            or any(
                not isinstance(point, list)
                or len(point) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in point)
                for point in points
            )
        ):
            raise CandidateParseError("points must be integer pairs")
        u = _parse_terms(inputs.get("u_terms"))
        laplacian = _add(
            _derivative(_derivative(u, 0), 0),
            _derivative(_derivative(u, 1), 1),
        )
        if laplacian:
            raise CandidateParseError("u is not harmonic")
        u_x = _derivative(u, 0)
        u_y = _derivative(u, 1)
        v_x = _scale(u_y, Fraction(-1))
        v_y = u_x
        partial = _integrate(v_x, 0)
        g_prime = _add(u_x, _scale(_derivative(partial, 1), Fraction(-1)))
        if any(x_power for (x_power, _) in g_prime):
            raise CandidateParseError("Cauchy-Riemann integration failed")
        conjugate = _add(partial, _integrate(g_prime, 1))
        constant = conjugate.get((0, 0), Fraction(0))
        conjugate = _add(conjugate, {(0, 0): -constant})
        if _derivative(conjugate, 0) != v_x:
            raise CandidateParseError("conjugate x-derivative mismatch")
        if _derivative(conjugate, 1) != v_y:
            raise CandidateParseError("conjugate y-derivative mismatch")
        conjugate_terms = _terms_text(conjugate)
        values = [fraction_text(_evaluate(u, x_value, y_value)) for x_value, y_value in points]
        answer = {
            "laplacian": 0,
            "conjugate": conjugate_terms,
            "values": values,
        }
        steps = (
            step_text("laplacian", value=0),
            step_text("harmonic_conjugate", value=conjugate_terms),
            step_text("boundary_values", value=values),
        )
        return answer, steps
