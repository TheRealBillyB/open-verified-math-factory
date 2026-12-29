from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text


def _taylor_coefficients(
    function: str,
    amplitude: int,
    scale: int,
    order: int,
) -> list[Fraction]:
    values = []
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
        elif function == "log1p":
            value = (
                Fraction(0)
                if power == 0
                else Fraction(
                    amplitude * (-1) ** (power + 1) * scale**power,
                    power,
                )
            )
        else:
            raise CandidateParseError("unsupported approximation function")
        values.append(value)
    return values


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
    try:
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
    except Exception as exc:
        raise CandidateParseError("Pade denominator system is singular") from exc
    denominator = [Fraction(1)] + [Fraction(int(value.p), int(value.q)) for value in solution]
    numerator = []
    for power in range(numerator_degree + 1):
        numerator.append(
            sum(
                (
                    denominator[column] * taylor[power - column]
                    for column in range(min(denominator_degree, power) + 1)
                ),
                Fraction(0),
            )
        )
    for power in range(numerator_degree + denominator_degree + 1):
        p_value = numerator[power] if power <= numerator_degree else Fraction(0)
        q_value = sum(
            (
                denominator[column] * taylor[power - column]
                for column in range(min(denominator_degree, power) + 1)
            ),
            Fraction(0),
        )
        if p_value != q_value:
            raise CandidateParseError("Pade series matching failed")
    return numerator, denominator


@register_verifier
class PadeApproximationVerifier(L3SpecVerifierBase):
    verifier_id = "msc41_pade_approximation_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "pade_approximation":
            raise CandidateParseError("unexpected task_type for approximation verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        function = inputs.get("function")
        amplitude = inputs.get("amplitude")
        scale = inputs.get("scale")
        numerator_degree = inputs.get("numerator_degree")
        denominator_degree = inputs.get("denominator_degree")
        if (
            function not in {"exp", "sin", "cos", "log1p"}
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in (amplitude, scale, numerator_degree, denominator_degree)
            )
            or numerator_degree > 8
            or denominator_degree > 8
        ):
            raise CandidateParseError("invalid Pade-approximation inputs")
        taylor = _taylor_coefficients(
            function,
            amplitude,
            scale,
            numerator_degree + denominator_degree,
        )
        numerator, denominator = _solve_pade(
            taylor,
            numerator_degree,
            denominator_degree,
        )
        answer = {
            "taylor": [fraction_text(value) for value in taylor],
            "numerator": [fraction_text(value) for value in numerator],
            "denominator": [fraction_text(value) for value in denominator],
        }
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
        return answer, steps
