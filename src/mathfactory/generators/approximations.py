from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, step_text
from .wave2_common import fraction_text

_FUNCTIONS = ("exp", "sin", "cos", "log1p")


def _taylor_coefficients(
    function: str,
    amplitude: int,
    scale: int,
    order: int,
) -> list[Fraction]:
    coefficients = []
    for power in range(order + 1):
        if function == "exp":
            value = Fraction(amplitude * scale**power, math.factorial(power))
        elif function == "sin":
            value = Fraction(
                amplitude * scale**power * (0, 1, 0, -1)[power % 4],
                math.factorial(power),
            )
        elif function == "cos":
            value = Fraction(
                amplitude * scale**power * (1, 0, -1, 0)[power % 4],
                math.factorial(power),
            )
        else:
            if power == 0:
                value = Fraction(0)
            else:
                value = Fraction(
                    amplitude * (-1) ** (power + 1) * scale**power,
                    power,
                )
        coefficients.append(value)
    return coefficients


def _solve_pade(
    taylor: list[Fraction],
    numerator_degree: int,
    denominator_degree: int,
) -> tuple[list[Fraction], list[Fraction]]:
    matrix = []
    rhs = []
    for row in range(denominator_degree):
        power = numerator_degree + 1 + row
        matrix.append(
            [
                taylor[power - column] if power >= column else 0
                for column in range(1, denominator_degree + 1)
            ]
        )
        rhs.append(-taylor[power])
    matrix_sp = sp.Matrix(
        [[sp.Rational(value.numerator, value.denominator) for value in row] for row in matrix]
    )
    rhs_sp = sp.Matrix([sp.Rational(value.numerator, value.denominator) for value in rhs])
    symbols = sp.symbols(f"q0:{denominator_degree}")
    solution_set = sp.linsolve((matrix_sp, rhs_sp), symbols)
    if solution_set is sp.EmptySet:
        raise ValueError("singular Pade system")
    solution = list(solution_set)[0]
    free_symbols = set().union(*(value.free_symbols for value in solution))
    solution = [
        sp.simplify(value.subs({symbol: 0 for symbol in free_symbols})) for value in solution
    ]
    denominator = [Fraction(1)] + [Fraction(int(value.p), int(value.q)) for value in solution]
    numerator = []
    for power in range(numerator_degree + 1):
        value = sum(
            (
                denominator[column] * taylor[power - column]
                for column in range(min(denominator_degree, power) + 1)
            ),
            Fraction(0),
        )
        numerator.append(value)
    return numerator, denominator


@register_generator
class PadeApproximationGenerator(L3SpecGenerator):
    generator_id = "msc41_pade_approximation_v1"
    verifier_id = "msc41_pade_approximation_verifier_v1"
    msc_codes = ("41A21", "41A20")
    msc_primary = "41"
    branch_name = "approximations_expansions"
    framing_type = "symbolic"
    structure_family = "msc41_pade_approximation_family"
    seed_scope = "msc41_pade_approximation_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 20 + 10 * difficulty
        while True:
            function = rng.choice(_FUNCTIONS)
            amplitude = rng.randint(1, bound)
            scale = rng.randint(1, bound)
            numerator_degree = rng.randint(1, 2 + difficulty // 3)
            denominator_degree = rng.randint(1, 2 + difficulty // 4)
            taylor = _taylor_coefficients(
                function,
                amplitude,
                scale,
                numerator_degree + denominator_degree,
            )
            try:
                numerator, denominator = _solve_pade(
                    taylor,
                    numerator_degree,
                    denominator_degree,
                )
                break
            except Exception:
                continue
        spec = {
            "spec_version": 1,
            "task_type": "pade_approximation",
            "inputs": {
                "function": function,
                "amplitude": amplitude,
                "scale": scale,
                "numerator_degree": numerator_degree,
                "denominator_degree": denominator_degree,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["taylor", "numerator", "denominator"],
            },
        }
        answer = json.dumps(
            {
                "taylor": [fraction_text(value) for value in taylor],
                "numerator": [fraction_text(value) for value in numerator],
                "denominator": [fraction_text(value) for value in denominator],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        steps = (
            step_text(
                "taylor_coefficients",
                value=[fraction_text(value) for value in taylor],
            ),
            step_text(
                "pade_numerator",
                value=[fraction_text(value) for value in numerator],
            ),
            step_text(
                "pade_denominator",
                value=[fraction_text(value) for value in denominator],
            ),
        )
        structure_key = (
            f"pade:function={function}:A={amplitude}:a={scale}"
            f":m={numerator_degree}:n={denominator_degree}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "For the dimensionless function "
            f"f(x) = {_function_text(values['function'], values['amplitude'], values['scale'])}, "
            "compute its Taylor coefficients c_0 through c_(m+n) about x = 0, "
            f"where m = {values['numerator_degree']} and "
            f"n = {values['denominator_degree']}. Then find the Pade [m/n] "
            "approximant p(x)/q(x), with deg(p) <= m, deg(q) <= n, q(0) = 1, "
            "and p-q*f = O(x^(m+n+1)). Return a JSON object with keys taylor, "
            "numerator, and denominator, each an ascending-coefficient list "
            "of exact rational strings."
        )


@register_generator
class PadeApproximationWordProblemGenerator(PadeApproximationGenerator):
    generator_id = "msc41_pade_approximation_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A dimensionless approximation problem uses "
            f"f(x) = {_function_text(values['function'], values['amplitude'], values['scale'])}. "
            f"For m = {values['numerator_degree']} and "
            f"n = {values['denominator_degree']}, find the Taylor "
            "coefficients through degree m+n and the Pade [m/n] numerator "
            "and denominator in ascending order with q(0)=1 and "
            "p(x)-q(x)f(x) = O(x^(m+n+1)). Return JSON with keys taylor, "
            "numerator, and denominator, each a list of exact rational "
            "strings."
        )


def _function_text(function: str, amplitude: int, scale: int) -> str:
    if function == "exp":
        return f"{amplitude}*exp({scale}*x)"
    if function == "sin":
        return f"{amplitude}*sin({scale}*x)"
    if function == "cos":
        return f"{amplitude}*cos({scale}*x)"
    return f"{amplitude}*log(1+{scale}*x)"
