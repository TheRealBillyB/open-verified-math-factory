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
class HeatEquationVerifier(SpecVerifierBase):
    verifier_id = "msc35_heat_mode_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        amplitude, diffusivity, mode = self._parse_spec(spec)
        x = sp.Symbol("x")
        t = sp.Symbol("t")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({x, t}):
            raise CandidateParseError("candidate must only contain x and t")

        residual = sp.diff(candidate, t) - diffusivity * sp.diff(candidate, x, 2)
        if not expression_is_zero(residual):
            raise CandidateParseError("candidate does not satisfy the heat equation")
        for boundary in (0, 1):
            if not expression_is_zero(candidate.subs(x, boundary)):
                raise CandidateParseError("candidate violates a boundary condition")
        expected_initial = amplitude * sp.sin(mode * sp.pi * x)
        if not expressions_equivalent(candidate.subs(t, 0), expected_initial):
            raise CandidateParseError("candidate does not satisfy the initial condition")

        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("pde_residual_zero", "boundary_and_initial_conditions"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "heat_equation_mode":
            raise CandidateParseError("unexpected task_type for heat verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        values = []
        for key in ("amplitude", "diffusivity", "mode"):
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise CandidateParseError(f"{key} must be a positive integer")
            values.append(value)
        return values[0], values[1], values[2]
