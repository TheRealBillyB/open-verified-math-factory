from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def legendre_polynomials(degree: int) -> list[sp.Expr]:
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


def _expansion_coefficients(a: int, b: int, degree: int) -> list[Fraction]:
    x = sp.Symbol("x")
    polynomials = legendre_polynomials(degree)
    remainder = sp.expand((a * x + b) ** degree)
    coefficients = [Fraction(0) for _ in range(degree + 1)]
    for order in range(degree, -1, -1):
        remainder = sp.expand(remainder)
        if remainder == 0:
            break
        polynomial = sp.Poly(remainder, x)
        if polynomial.degree() != order:
            continue
        leading = sp.Poly(polynomials[order], x).LC()
        coefficient = sp.Rational(polynomial.LC()) / leading
        coefficients[order] = Fraction(int(coefficient.p), int(coefficient.q))
        remainder = sp.expand(remainder - coefficient * polynomials[order])
    if sp.expand(remainder) != 0:
        raise ValueError("Legendre expansion did not terminate")
    return coefficients


@register_generator
class LegendreExpansionGenerator(L2SpecGenerator):
    generator_id = "msc33_legendre_expansion_v1"
    verifier_id = "msc33_legendre_expansion_verifier_v1"
    msc_codes = ("33C45",)
    msc_primary = "33"
    branch_name = "special_functions"
    framing_type = "symbolic"
    structure_family = "msc33_legendre_expansion_family"
    seed_scope = "msc33_legendre_expansion_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 2 + (difficulty - 1) // 2
        bound = 5 + 2 * difficulty
        a = rng.choice([value for value in range(-bound, bound + 1) if value])
        b = rng.randint(-bound, bound)
        coefficients = _expansion_coefficients(a, b, degree)
        x = sp.Symbol("x")
        polynomials = legendre_polynomials(degree)
        basis = []
        for polynomial in polynomials:
            coefficients_in_x = sp.Poly(polynomial, x)
            basis.append(
                [
                    _exact_rational_text(coefficients_in_x.nth(power))
                    for power in range(coefficients_in_x.degree() + 1)
                ]
            )
        target = sp.expand((a * x + b) ** degree)
        target_polynomial = sp.Poly(target, x)
        projections = []
        for order, polynomial in enumerate(polynomials):
            moment = _integrate_polynomial_on_unit_interval(
                target_polynomial * sp.Poly(polynomial, x)
            )
            norm = sp.Rational(2, 2 * order + 1)
            coefficient = sp.simplify(moment / norm)
            projections.append(
                {
                    "order": order,
                    "moment": _exact_rational_text(moment),
                    "norm": _exact_rational_text(norm),
                    "coefficient": _exact_rational_text(coefficient),
                }
            )
        steps = (
            step_text("legendre_recurrence", basis=basis),
            step_text("orthogonality", projections=projections),
        )
        spec = {
            "spec_version": 1,
            "task_type": "legendre_expansion",
            "inputs": {"a": a, "b": b, "degree": degree},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["coefficients"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {"coefficients": [fraction_text(value) for value in coefficients]},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"legendre_expansion:degree={degree}:a={a}:b={b}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Expand ({values['a']}*x + ({values['b']}))**{values['degree']} "
            "in the Legendre basis P_0(x), P_1(x), ... on [-1, 1]. Return a JSON "
            "object with key coefficients, a list [c_0, c_1, ...] of exact "
            "rationals in ascending Legendre degree such that the polynomial "
            "equals sum_k c_k*P_k(x)."
        )


@register_generator
class LegendreExpansionWordProblemGenerator(LegendreExpansionGenerator):
    generator_id = "msc33_legendre_expansion_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A polynomial signal on [-1, 1] is "
            f"f(x) = ({values['a']}*x + ({values['b']}))**{values['degree']}. "
            "Write f in the standard Legendre polynomial basis. Return JSON "
            "with key coefficients, listing exact rational coefficients "
            "[c_0, c_1, ...] in ascending Legendre degree so that "
            "f(x) = sum_k c_k*P_k(x)."
        )
