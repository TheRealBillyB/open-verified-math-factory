from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, join_signed_terms, polynomial_text


def _expression_text(coefficients: list[int]) -> str:
    return polynomial_text(coefficients)


def _kernel_text(coefficient: int, power: int) -> str:
    if power == 0:
        return str(coefficient)
    body = "x*t" if power == 1 else f"x**{power}*t**{power}"
    if coefficient == 1:
        return body
    if coefficient == -1:
        return f"-{body}"
    return f"{coefficient}*{body}"


def _fredholm_solution_steps(
    moments: list[sp.Expr],
    matrix: sp.Matrix,
    rhs: sp.Matrix,
    correction: list[sp.Expr],
    solution: sp.Expr,
) -> tuple[str, ...]:
    return (
        step_text(
            "forcing_moment_integrals",
            formula="m_j = integral_0^1 t**j*f(t) dt",
            moments=[sp.sstr(value) for value in moments],
        ),
        step_text(
            "separable_moment_system",
            equation="c = m + scale*K*c",
            matrix=[
                [sp.sstr(matrix[row, column]) for column in range(matrix.cols)]
                for row in range(matrix.rows)
            ],
            rhs=[sp.sstr(rhs[row]) for row in range(rhs.rows)],
        ),
        step_text(
            "moment_solution",
            moments=[sp.sstr(value) for value in correction],
        ),
        step_text(
            "reconstruct_solution",
            polynomial_correction=[sp.sstr(value) for value in correction],
            value=sp.sstr(solution),
        ),
    )


@register_generator
class FredholmSeparableGenerator(L2SpecGenerator):
    generator_id = "msc45_fredholm_separable_v1"
    verifier_id = "msc45_fredholm_separable_verifier_v1"
    msc_codes = ("45B05",)
    msc_primary = "45"
    branch_name = "integral_equations"
    framing_type = "symbolic"
    structure_family = "msc45_fredholm_separable_family"
    seed_scope = "msc45_fredholm_separable_family"
    answer_format = "sympy_expr"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        term_count = 1 + difficulty // 3
        forcing_degree = 1 + (difficulty - 1) // 4
        bound = 1 + difficulty // 2
        x = sp.Symbol("x")
        for _ in range(100):
            kernel = [rng.randint(-bound, bound) for _ in range(term_count)]
            if not any(kernel):
                continue
            forcing = [rng.randint(-bound, bound) for _ in range(forcing_degree)]
            leading = rng.choice([value for value in range(-bound, bound + 1) if value])
            forcing.append(leading)
            scale = rng.choice([value for value in range(-3, 4) if value])
            matrix = sp.Matrix(
                term_count,
                term_count,
                lambda row, column, scale=scale, kernel=kernel: (
                    (1 if row == column else 0) - sp.Rational(scale * kernel[row], row + column + 1)
                ),
            )
            if matrix.det() == 0:
                continue
            moments = [
                sum(
                    sp.Rational(coefficient, power + row + 1)
                    for power, coefficient in enumerate(forcing)
                )
                for row in range(term_count)
            ]
            rhs = sp.Matrix([scale * kernel[row] * moments[row] for row in range(term_count)])
            correction = list(matrix.LUsolve(rhs))
            solution = sp.expand(
                sum(coefficient * x**power for power, coefficient in enumerate(forcing))
                + sum(correction[power] * x**power for power in range(term_count))
            )
            spec = {
                "spec_version": 1,
                "task_type": "fredholm_separable",
                "inputs": {
                    "kernel": kernel,
                    "forcing": forcing,
                    "scale": scale,
                },
                "answer_schema": {"kind": "sympy_expr", "variable": "x"},
            }
            structure_key = (
                f"fredholm_separable:kernel={tuple(kernel)}:forcing={tuple(forcing)}:scale={scale}"
            )
            answer = sp.sstr(solution)
            steps = _fredholm_solution_steps(
                moments,
                matrix,
                rhs,
                correction,
                solution,
            )
            return spec, answer, steps, structure_key
        raise RuntimeError("unable to generate a nonsingular Fredholm system")

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        kernel_text = join_signed_terms(
            [
                _kernel_text(coefficient, power)
                for power, coefficient in enumerate(values["kernel"])
                if coefficient
            ]
        )
        return (
            f"Solve u(x) = {_expression_text(values['forcing'])} + "
            f"({values['scale']})*integral_0^1 ({kernel_text})*u(t) dt. "
            "Return an exact closed-form expression for u(x) in x."
        )


@register_generator
class FredholmSeparableWordProblemGenerator(FredholmSeparableGenerator):
    generator_id = "msc45_fredholm_separable_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        kernel_text = join_signed_terms(
            [
                _kernel_text(coefficient, power)
                for power, coefficient in enumerate(values["kernel"])
                if coefficient
            ]
        )
        return (
            "A linear Fredholm integral equation has the form "
            f"u(x) = {_expression_text(values['forcing'])} + "
            f"({values['scale']})*integral_0^1 ({kernel_text})*u(t) dt. "
            "Find the unknown function as an exact closed-form expression in x."
        )
