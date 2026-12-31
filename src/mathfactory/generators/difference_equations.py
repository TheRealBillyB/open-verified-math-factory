from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator


def _canonical_recurrence_solution(
    order: int,
    recurrence: list[int],
    initial: list[int],
) -> tuple[list[int], sp.Expr]:
    symbol = sp.Symbol("lambda")
    polynomial = symbol**order - sum(
        coefficient * symbol ** (order - index - 1) for index, coefficient in enumerate(recurrence)
    )
    roots = sp.roots(sp.Poly(polynomial, symbol), symbol)
    if len(roots) != order or any(not root.is_Rational for root in roots):
        raise ValueError("recurrence must have distinct rational characteristic roots")
    ordered_roots = sorted(int(root) for root in roots)
    vandermonde = sp.Matrix(
        order,
        order,
        lambda row, column: ordered_roots[column] ** row,
    )
    coefficients = vandermonde.LUsolve(sp.Matrix(initial))
    t = sp.Symbol("t")
    solution = sp.expand(
        sum(coefficients[index] * ordered_roots[index] ** t for index in range(order))
    )
    return ordered_roots, solution


def _recurrence_steps(
    order: int,
    recurrence: list[int],
    initial: list[int],
) -> tuple[str, ...]:
    roots, solution = _canonical_recurrence_solution(order, recurrence, initial)
    return (
        step_text(
            "characteristic_roots",
            order=order,
            recurrence=recurrence,
            roots=roots,
        ),
        step_text("initial_conditions", initial=initial),
        step_text("closed_form", expression=sp.sstr(solution)),
    )


def _sequence_term(shift: int) -> str:
    return "u(t)" if shift == 0 else f"u(t+{shift})"


@register_generator
class LinearRecurrenceClosedFormGenerator(L2SpecGenerator):
    generator_id = "msc39_linear_recurrence_closed_form_v1"
    verifier_id = "msc39_linear_recurrence_closed_form_verifier_v1"
    msc_codes = ("39A10",)
    msc_primary = "39"
    branch_name = "difference_equations"
    framing_type = "symbolic"
    structure_family = "msc39_linear_recurrence_closed_form_family"
    seed_scope = "msc39_linear_recurrence_closed_form_family"
    answer_format = "sympy_expr"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        order = 1 if difficulty <= 3 else 2 if difficulty <= 7 else 3
        root_bound = 2 + difficulty // 2
        roots = rng.sample(
            [value for value in range(-root_bound, root_bound + 1) if value],
            k=order,
        )
        symbol = sp.Symbol("lambda")
        characteristic = sp.Poly(
            sp.expand(sp.prod(symbol - root for root in roots)),
            symbol,
        )
        descending = [int(value) for value in characteristic.all_coeffs()]
        recurrence = [-value for value in descending[1:]]
        bound = 2 + difficulty
        initial = [rng.randint(-bound, bound) for _ in range(order)]
        vandermonde = sp.Matrix(
            order,
            order,
            lambda row, column: roots[column] ** row,
        )
        coefficients = vandermonde.LUsolve(sp.Matrix(initial))
        t = sp.Symbol("t")
        solution = sp.expand(sum(coefficients[index] * roots[index] ** t for index in range(order)))
        spec = {
            "spec_version": 1,
            "task_type": "linear_recurrence_closed_form",
            "inputs": {
                "order": order,
                "recurrence": recurrence,
                "initial": initial,
            },
            "answer_schema": {"kind": "sympy_expr", "variable": "t"},
        }
        structure_key = (
            f"linear_recurrence:order={order}:recurrence={tuple(recurrence)}"
            f":initial={tuple(initial)}"
        )
        return spec, sp.sstr(solution), _recurrence_steps(order, recurrence, initial), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        order = values["order"]
        terms = " + ".join(
            f"({coefficient})*{_sequence_term(order - index - 1)}"
            for index, coefficient in enumerate(values["recurrence"])
        )
        return (
            f"A sequence u(t), indexed by integers t >= 0, satisfies "
            f"u(t+{order}) = {terms} for all t >= 0, with initial values "
            f"u(0..{order - 1}) = {values['initial']}. Find a closed-form "
            "expression for u(t) in t."
        )


@register_generator
class LinearRecurrenceClosedFormWordProblemGenerator(LinearRecurrenceClosedFormGenerator):
    generator_id = "msc39_linear_recurrence_closed_form_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        order = values["order"]
        terms = " + ".join(
            f"({coefficient})*{_sequence_term(order - index - 1)}"
            for index, coefficient in enumerate(values["recurrence"])
        )
        return (
            "A discrete-time process obeys the linear recurrence "
            f"u(t+{order}) = {terms}, with initial terms "
            f"u(0..{order - 1}) = {values['initial']}. Determine the exact "
            "closed-form sequence value u(t) as an expression in the integer "
            "index t >= 0."
        )
