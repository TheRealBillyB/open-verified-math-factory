from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_sympy_expression
from .spec_base import SpecVerifierBase


@register_verifier
class LinearRecurrenceClosedFormVerifier(SpecVerifierBase):
    verifier_id = "msc39_linear_recurrence_closed_form_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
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
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("initial_terms_verified", "recurrence_residual_zero"),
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
