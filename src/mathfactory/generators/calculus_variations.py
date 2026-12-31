from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, polynomial_text


def _forcing_text(coefficients: list[int]) -> str:
    return polynomial_text(coefficients)


def _particular_polynomial(k: int, forcing: list[int]) -> sp.Expr:
    x = sp.Symbol("x")
    degree = len(forcing) - 1
    coefficients = [sp.Rational(0) for _ in range(degree + 1)]
    for power in range(degree, -1, -1):
        higher = (power + 2) * (power + 1) * coefficients[power + 2] if power + 2 <= degree else 0
        coefficients[power] = sp.Rational(forcing[power], k**2) - sp.Rational(higher, k**2)
    return sp.expand(sum(coefficient * x**power for power, coefficient in enumerate(coefficients)))


def _euler_lagrange_steps(
    k: int,
    forcing: list[int],
    left: int,
    right: int,
) -> tuple[str, ...]:
    """Derive the Euler-Lagrange equation and its boundary-pinned extremal."""

    x = sp.Symbol("x")
    forcing_expr = sum(coefficient * x**power for power, coefficient in enumerate(forcing))
    y = sp.Function("y")(x)
    y_prime = sp.diff(y, x)
    lagrangian = y_prime**2 - k**2 * y**2 + 2 * forcing_expr * y
    d_l_dy = sp.diff(lagrangian, y)
    d_l_dy_prime = sp.diff(lagrangian, y_prime)
    euler_lagrange = sp.expand(sp.diff(d_l_dy_prime, x) - d_l_dy)

    particular = _particular_polynomial(k, forcing)
    c_cos = left - particular.subs(x, 0)
    c_sin = (right - particular.subs(x, 1) - c_cos * sp.cos(k)) / sp.sin(k)
    homogeneous = c_cos * sp.cos(k * x) + c_sin * sp.sin(k * x)
    solution = particular + c_cos * sp.cos(k * x) + c_sin * sp.sin(k * x)
    residual = sp.diff(solution, x, 2) + k**2 * solution - forcing_expr
    return (
        step_text(
            "euler_lagrange_derivative",
            dL_dy=sp.sstr(d_l_dy),
            dL_dy_prime=sp.sstr(d_l_dy_prime),
            equation=sp.sstr(sp.Eq(euler_lagrange, 0)),
        ),
        step_text(
            "extremal_ansatz",
            particular=sp.sstr(particular),
            c_cos=sp.sstr(c_cos),
            c_sin=sp.sstr(c_sin),
            homogeneous=sp.sstr(homogeneous),
        ),
        step_text(
            "extremal_solution",
            solution=sp.sstr(solution),
            residual=sp.sstr(sp.expand(residual)),
            boundaries=[left, right],
        ),
    )


@register_generator
class EulerLagrangeExtremalGenerator(L2SpecGenerator):
    generator_id = "msc49_euler_lagrange_extremal_v1"
    verifier_id = "msc49_euler_lagrange_extremal_verifier_v1"
    msc_codes = ("49K15",)
    msc_primary = "49"
    branch_name = "calculus_of_variations"
    framing_type = "symbolic"
    structure_family = "msc49_euler_lagrange_extremal_family"
    seed_scope = "msc49_euler_lagrange_extremal_family"
    answer_format = "sympy_expr"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        k = 1 + difficulty // 2
        forcing_degree = 0 if difficulty <= 3 else 1 + (difficulty - 4) // 3
        bound = 2 + difficulty
        forcing = [rng.randint(-bound, bound) for _ in range(forcing_degree)]
        leading = rng.choice([value for value in range(-bound, bound + 1) if value])
        forcing.append(leading)
        left = rng.randint(-bound, bound)
        right = rng.randint(-bound, bound)
        x = sp.Symbol("x")
        particular = _particular_polynomial(k, forcing)
        c_cos = left - particular.subs(x, 0)
        c_sin = (right - particular.subs(x, 1) - c_cos * sp.cos(k)) / sp.sin(k)
        solution = particular + c_cos * sp.cos(k * x) + c_sin * sp.sin(k * x)
        spec = {
            "spec_version": 1,
            "task_type": "euler_lagrange_extremal",
            "inputs": {
                "k": k,
                "forcing": forcing,
                "boundaries": [left, right],
            },
            "answer_schema": {"kind": "sympy_expr", "variable": "x"},
        }
        structure_key = f"euler_lagrange:k={k}:forcing={tuple(forcing)}:boundaries={(left, right)}"
        return (
            spec,
            sp.sstr(solution),
            _euler_lagrange_steps(k, forcing, left, right),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        k = values["k"]
        forcing = _forcing_text(values["forcing"])
        left, right = values["boundaries"]
        return (
            "Find the Euler-Lagrange extremal y(x) of the functional "
            f"J[y] = integral_0^1 [(y')**2 - {k}**2*y**2 + 2*({forcing})*y] dx "
            f"subject to y(0) = {left} and y(1) = {right}. Return an exact "
            "closed-form expression in x."
        )


@register_generator
class EulerLagrangeExtremalWordProblemGenerator(EulerLagrangeExtremalGenerator):
    generator_id = "msc49_euler_lagrange_extremal_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        k = values["k"]
        forcing = _forcing_text(values["forcing"])
        left, right = values["boundaries"]
        return (
            "An action functional for a path y(x) on [0, 1] is "
            f"J[y] = integral_0^1 [(y')**2 - {k}**2*y**2 + 2*({forcing})*y] dx. "
            f"The path is pinned by y(0) = {left} and y(1) = {right}. Find the "
            "Euler-Lagrange stationary path as an exact closed-form expression in x."
        )
