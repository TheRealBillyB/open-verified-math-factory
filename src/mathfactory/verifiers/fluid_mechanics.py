from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expression_is_zero,
    expressions_equivalent,
    parse_sympy_expression,
)
from .spec_base import SpecVerifierBase


@register_verifier
class ChannelFlowProfileVerifier(SpecVerifierBase):
    verifier_id = "msc76_channel_flow_profile_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        gradient, gradient_slope, viscosity, height, top_velocity = self._parse_spec(spec)
        y = sp.Symbol("y")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({y}):
            raise CandidateParseError("profile must be an expression in y")
        if not expression_is_zero(
            viscosity * sp.diff(candidate, y, 2) - gradient - gradient_slope * y
        ):
            raise CandidateParseError("profile does not satisfy the momentum equation")
        if not expressions_equivalent(candidate.subs(y, 0), sp.Integer(0)):
            raise CandidateParseError("lower no-slip condition is not satisfied")
        if not expressions_equivalent(candidate.subs(y, height), sp.Integer(top_velocity)):
            raise CandidateParseError("upper boundary condition is not satisfied")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("momentum_residual_zero", "boundary_conditions_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "channel_flow_profile":
            raise CandidateParseError("unexpected task_type for fluid verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        gradient = inputs.get("gradient")
        gradient_slope = inputs.get("gradient_slope")
        viscosity = inputs.get("viscosity")
        height = inputs.get("height")
        top_velocity = inputs.get("top_velocity")
        if (
            isinstance(gradient, bool)
            or not isinstance(gradient, int)
            or gradient == 0
            or isinstance(gradient_slope, bool)
            or not isinstance(gradient_slope, int)
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in (viscosity, height)
            )
            or isinstance(top_velocity, bool)
            or not isinstance(top_velocity, int)
        ):
            raise CandidateParseError("invalid channel-flow parameters")
        return gradient, gradient_slope, viscosity, height, top_velocity
