from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expressions_equivalent,
    parse_sympy_expression,
)
from .spec_base import SpecVerifierBase


@register_verifier
class LinearOdeVerifier(SpecVerifierBase):
    verifier_id = "msc34_linear_ode_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        a, b, y0 = self._parse_spec(spec)
        t = sp.Symbol("t")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({t}):
            raise CandidateParseError("candidate must only contain the variable t")
        if not expressions_equivalent(sp.diff(candidate, t), a * candidate + b):
            raise CandidateParseError("candidate does not satisfy the differential equation")
        initial_value = candidate.subs(t, 0)
        if not expressions_equivalent(initial_value, sp.Integer(y0)):
            raise CandidateParseError("candidate does not satisfy the initial condition")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("ode_residual_zero", "initial_condition_satisfied"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "first_order_linear_ode":
            raise CandidateParseError("unexpected task_type for ODE verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        values = []
        for key in ("a", "b", "y0"):
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise CandidateParseError(f"{key} must be an integer")
            values.append(value)
        if values[0] == 0:
            raise CandidateParseError("a must be nonzero")
        return values[0], values[1], values[2]
