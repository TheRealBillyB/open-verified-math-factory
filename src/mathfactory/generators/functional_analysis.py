from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator


def _moment(a: int, b: int, power: int) -> Fraction:
    return Fraction(b ** (power + 1) - a ** (power + 1), power + 1)


def _monic_orthogonal_polynomial(a: int, b: int, degree: int) -> sp.Expr:
    x = sp.Symbol("x")
    gram = sp.Matrix(
        degree,
        degree,
        lambda row, column: sp.Rational(
            _moment(a, b, row + column).numerator,
            _moment(a, b, row + column).denominator,
        ),
    )
    rhs = sp.Matrix(
        [
            sp.Rational(
                _moment(a, b, degree + column).numerator,
                _moment(a, b, degree + column).denominator,
            )
            for column in range(degree)
        ]
    )
    coefficients = gram.LUsolve(rhs)
    return sp.expand(x**degree - sum(coefficients[index] * x**index for index in range(degree)))


def _gram_schmidt_steps(a: int, b: int, degree: int) -> tuple[str, ...]:
    """Exact projection coefficients and orthogonal norms for the monomial basis."""

    x = sp.Symbol("x")

    def moment(power: int) -> sp.Rational:
        value = _moment(a, b, power)
        return sp.Rational(value.numerator, value.denominator)

    def inner(left: sp.Expr, right: sp.Expr) -> sp.Expr:
        polynomial = sp.Poly(sp.expand(left * right), x)
        total = sp.Rational(0)
        for powers, coefficient in polynomial.terms():
            total += coefficient * moment(powers[0])
        return total

    projections: list[dict[str, object]] = []
    norms_squared: list[str] = []
    orthogonal: list[sp.Expr] = []
    for order in range(degree + 1):
        value = x**order
        coefficients: list[str] = []
        for previous in orthogonal:
            coefficient = sp.cancel(inner(x**order, previous) / inner(previous, previous))
            coefficients.append(sp.sstr(coefficient))
            value = sp.expand(value - coefficient * previous)
        value = sp.expand(value)
        orthogonal.append(value)
        norms_squared.append(sp.sstr(sp.cancel(inner(value, value))))
        if order:
            projections.append(
                {
                    "order": order,
                    "coefficients": coefficients,
                    "residual": sp.sstr(value),
                }
            )
    return (
        step_text("gram_schmidt_projections", projections=projections),
        step_text("gram_schmidt_norms", norms_squared=norms_squared),
        step_text(
            "monic_orthogonal_polynomial",
            degree=degree,
            polynomial=sp.sstr(orthogonal[-1]),
            monic=True,
        ),
    )


@register_generator
class GramSchmidtPolynomialGenerator(L2SpecGenerator):
    generator_id = "msc46_gram_schmidt_polynomial_v1"
    verifier_id = "msc46_gram_schmidt_polynomial_verifier_v1"
    msc_codes = ("46C05",)
    msc_primary = "46"
    branch_name = "functional_analysis"
    framing_type = "symbolic"
    structure_family = "msc46_gram_schmidt_polynomial_family"
    seed_scope = "msc46_gram_schmidt_polynomial_family"
    answer_format = "sympy_expr"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 1 + (difficulty - 1) // 2
        bound = 5 + 4 * difficulty
        a = -rng.randint(1, bound)
        b = rng.randint(1, bound)
        polynomial = _monic_orthogonal_polynomial(a, b, degree)
        spec = {
            "spec_version": 1,
            "task_type": "gram_schmidt_polynomial",
            "inputs": {"a": a, "b": b, "degree": degree},
            "answer_schema": {"kind": "sympy_expr", "variable": "x"},
        }
        structure_key = f"gram_schmidt:a={a}:b={b}:degree={degree}"
        return spec, sp.sstr(polynomial), _gram_schmidt_steps(a, b, degree), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"In L^2([{values['a']}, {values['b']}]) with inner product "
            "<f,g> = integral_a^b f(x)*g(x) dx, apply Gram-Schmidt to "
            f"1, x, ..., x**{values['degree']}. Return the monic degree-"
            f"{values['degree']} polynomial orthogonal to every polynomial of "
            "lower degree as an exact expression in x."
        )


@register_generator
class GramSchmidtPolynomialWordProblemGenerator(GramSchmidtPolynomialGenerator):
    generator_id = "msc46_gram_schmidt_polynomial_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A function space on "
            f"[{values['a']}, {values['b']}] uses <f,g> = "
            "integral_a^b f(x)*g(x) dx. Starting from the monomial basis "
            f"1, x, ..., x**{values['degree']}, construct the monic degree-"
            f"{values['degree']} orthogonal polynomial. Return it as an exact "
            "expression in x."
        )
