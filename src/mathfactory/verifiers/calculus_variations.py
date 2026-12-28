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
from .wave2_common import trig_expression_zero


@register_verifier
class EulerLagrangeExtremalVerifier(SpecVerifierBase):
    verifier_id = "msc49_euler_lagrange_extremal_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        k, forcing, left, right = self._parse_spec(spec)
        x = sp.Symbol("x")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({x}):
            raise CandidateParseError("extremal must be an expression in x")
        forcing_expr = sum(coefficient * x**power for power, coefficient in enumerate(forcing))
        residual = sp.diff(candidate, x, 2) + k**2 * candidate - forcing_expr
        if not trig_expression_zero(residual):
            raise CandidateParseError("candidate does not satisfy Euler-Lagrange")
        if not expressions_equivalent(candidate.subs(x, 0), sp.Integer(left)):
            raise CandidateParseError("left boundary condition is not satisfied")
        if not expressions_equivalent(candidate.subs(x, 1), sp.Integer(right)):
            raise CandidateParseError("right boundary condition is not satisfied")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("euler_lagrange_residual_zero", "boundary_conditions_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[int], int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "euler_lagrange_extremal":
            raise CandidateParseError("unexpected task_type for Euler-Lagrange verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        k = inputs.get("k")
        forcing = inputs.get("forcing")
        boundaries = inputs.get("boundaries")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 12:
            raise CandidateParseError("k must be from 1 to 12")
        if (
            not isinstance(forcing, list)
            or not 1 <= len(forcing) <= 8
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in forcing
            )
            or forcing[-1] == 0
        ):
            raise CandidateParseError("forcing must be a bounded nonzero polynomial")
        if (
            not isinstance(boundaries, list)
            or len(boundaries) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in boundaries
            )
        ):
            raise CandidateParseError("boundaries must be two bounded integers")
        return k, list(forcing), boundaries[0], boundaries[1]
