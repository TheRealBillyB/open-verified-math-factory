from __future__ import annotations

import random
from math import factorial
from typing import Any

import sympy as sp

from ..registry import register_generator
from .wave2_common import L2SpecGenerator, polynomial_text


def _transform_expression(
    coefficients: list[int],
    kind: str,
    a: int,
    b: int,
) -> sp.Expr:
    s = sp.Symbol("s")
    if kind == "polynomial":
        return sum(
            coefficient * factorial(power) / s ** (power + 1)
            for power, coefficient in enumerate(coefficients)
        )
    if kind == "exp":
        return sum(
            coefficient * factorial(power) / (s - a) ** (power + 1)
            for power, coefficient in enumerate(coefficients)
        )
    base = b / ((s - a) ** 2 + b**2) if kind == "exp_sin" else (s - a) / ((s - a) ** 2 + b**2)
    result = sp.Integer(0)
    for power, coefficient in enumerate(coefficients):
        result += coefficient * (-1) ** power * sp.diff(base, s, power)
    return sp.simplify(result)


def _function_text(coefficients: list[int], kind: str, a: int, b: int) -> str:
    polynomial = polynomial_text(coefficients, "t")
    if kind == "polynomial":
        return polynomial
    if kind == "exp":
        return f"({polynomial})*exp({a}*t)"
    if kind == "exp_sin":
        return f"({polynomial})*exp({a}*t)*sin({b}*t)"
    return f"({polynomial})*exp({a}*t)*cos({b}*t)"


@register_generator
class LaplaceTransformGenerator(L2SpecGenerator):
    generator_id = "msc44_laplace_transform_v1"
    verifier_id = "msc44_laplace_transform_verifier_v1"
    msc_codes = ("44A10",)
    msc_primary = "44"
    branch_name = "integral_transforms"
    framing_type = "symbolic"
    structure_family = "msc44_laplace_transform_family"
    seed_scope = "msc44_laplace_transform_family"
    answer_format = "sympy_expr"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        length = 1 + difficulty // 4
        bound = 2 + difficulty
        coefficients = [rng.randint(-bound, bound) for _ in range(length - 1)]
        leading = rng.choice([value for value in range(-bound, bound + 1) if value])
        coefficients.append(leading)
        if difficulty <= 3:
            kind = "polynomial"
            a = 0
            b = 0
        elif difficulty <= 7:
            kind = "exp"
            a = rng.choice([value for value in range(-3, 4) if value])
            b = 0
        else:
            kind = rng.choice(["exp_sin", "exp_cos"])
            a = rng.choice([value for value in range(-3, 4) if value])
            b = rng.randint(1, 2 + difficulty // 2)
        transform = _transform_expression(coefficients, kind, a, b)
        spec = {
            "spec_version": 1,
            "task_type": "laplace_transform",
            "inputs": {
                "coefficients": coefficients,
                "kind": kind,
                "a": a,
                "b": b,
            },
            "answer_schema": {"kind": "sympy_expr", "variable": "s"},
        }
        structure_key = (
            f"laplace_transform:kind={kind}:coefficients={tuple(coefficients)}:a={a}:b={b}"
        )
        return spec, sp.sstr(transform), (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        function = _function_text(values["coefficients"], values["kind"], values["a"], values["b"])
        return (
            "Using the convention F(s) = integral_0^oo e^(-s*t)*f(t) dt, "
            f"find the Laplace transform of f(t) = {function}. Return an exact "
            "expression in s."
        )


@register_generator
class LaplaceTransformWordProblemGenerator(LaplaceTransformGenerator):
    generator_id = "msc44_laplace_transform_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        function = _function_text(values["coefficients"], values["kind"], values["a"], values["b"])
        return (
            "A causal signal is "
            f"f(t) = {function} for t >= 0. With the Laplace transform defined "
            "by F(s) = integral_0^oo e^(-s*t)*f(t) dt, compute F(s) as an "
            "exact expression in s."
        )
