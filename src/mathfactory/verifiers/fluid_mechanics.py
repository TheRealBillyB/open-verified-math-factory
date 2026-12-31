from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expression_is_zero,
    expressions_equivalent,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _flow_steps(
    gradient: int,
    gradient_slope: int,
    viscosity: int,
    height: int,
    top_velocity: int,
) -> tuple[str, ...]:
    y = sp.Symbol("y")
    particular = sp.Rational(gradient, 2 * viscosity) * y * (y - height) + sp.Rational(
        gradient_slope, 6 * viscosity
    ) * y * (y * y - height * height)
    linear_coefficient = sp.Rational(top_velocity, height)
    profile = sp.expand(particular + linear_coefficient * y)
    return (
        step_text(
            "integrate_momentum",
            particular=sp.sstr(particular),
            constant=sp.sstr(sp.Integer(0)),
            linear_coefficient=sp.sstr(linear_coefficient),
        ),
        step_text("boundary_value_profile", expression=sp.sstr(profile)),
    )


@register_verifier
class ChannelFlowProfileVerifier(SpecVerifierBase):
    verifier_id = "msc76_channel_flow_profile_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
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
        level, step_checks = verify_optional_steps(
            steps,
            _flow_steps(gradient, gradient_slope, viscosity, height, top_velocity),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("momentum_residual_zero", "boundary_conditions_verified", *step_checks),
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
