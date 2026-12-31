from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_sympy_expression
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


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
        raise CandidateParseError("recurrence roots must be distinct rationals")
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


@register_verifier
class LinearRecurrenceClosedFormVerifier(SpecVerifierBase):
    verifier_id = "msc39_linear_recurrence_closed_form_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        order, recurrence, initial = self._parse_spec(spec)
        t = sp.Symbol("t")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({t}):
            raise CandidateParseError("closed form must be an expression in t")
        for index, expected in enumerate(initial):
            if sp.simplify(candidate.subs(t, index) - expected) != 0:
                raise CandidateParseError("initial term is not satisfied")
        residual = candidate.subs(t, t + order)
        for index, coefficient in enumerate(recurrence, start=1):
            residual -= coefficient * candidate.subs(t, t + order - index)
        residual = sp.expand_power_exp(residual)
        if sp.simplify(residual) != 0:
            raise CandidateParseError("candidate does not satisfy the recurrence")
        level, step_checks = verify_optional_steps(
            steps,
            _recurrence_steps(order, recurrence, initial),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("initial_terms_verified", "recurrence_residual_zero", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[int], list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "linear_recurrence_closed_form":
            raise CandidateParseError("unexpected task_type for recurrence verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        order = inputs.get("order")
        recurrence = inputs.get("recurrence")
        initial = inputs.get("initial")
        if isinstance(order, bool) or not isinstance(order, int) or not 1 <= order <= 4:
            raise CandidateParseError("order must be from 1 to 4")
        if (
            not isinstance(recurrence, list)
            or len(recurrence) != order
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -1000 <= value <= 1000
                for value in recurrence
            )
        ):
            raise CandidateParseError("recurrence coefficients must be bounded integers")
        if (
            not isinstance(initial, list)
            or len(initial) != order
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -1000 <= value <= 1000
                for value in initial
            )
        ):
            raise CandidateParseError("initial terms must be bounded integers")
        return order, list(recurrence), list(initial)
