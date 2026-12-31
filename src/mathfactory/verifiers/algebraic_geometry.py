from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


@register_verifier
class PlaneCurveTangentVerifier(SpecVerifierBase):
    verifier_id = "msc14_plane_curve_tangent_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        degree, a, b, x0, y0 = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"slope", "intercept"}:
            raise CandidateParseError("candidate must contain slope and intercept")
        slope = fraction_value(candidate["slope"], label="slope")
        intercept = fraction_value(candidate["intercept"], label="intercept")
        if y0 * y0 != x0**degree + a * x0 + b:
            raise CandidateParseError("point does not lie on the curve")
        expected_slope = Fraction(degree * x0 ** (degree - 1) + a, 2 * y0)
        expected_intercept = y0 - expected_slope * x0
        if slope != expected_slope or intercept != expected_intercept:
            raise CandidateParseError("candidate is not the tangent line")
        gradient = [-(degree * x0 ** (degree - 1) + a), 2 * y0]
        line_value = expected_slope * x0 + expected_intercept
        expected_steps = (
            step_text(
                "tangent_gradient",
                point=[x0, y0],
                gradient=gradient,
                slope=fraction_text(expected_slope),
            ),
            step_text(
                "tangent_line_evaluation",
                point=[x0, y0],
                line_value=fraction_text(line_value),
                intercept=fraction_text(expected_intercept),
                residual=fraction_text(line_value - y0),
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("point_on_curve", "tangent_equation_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "plane_curve_tangent":
            raise CandidateParseError("unexpected task_type for curve verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        degree = inputs.get("degree")
        a = inputs.get("a")
        b = inputs.get("b")
        point = inputs.get("point")
        if isinstance(degree, bool) or not isinstance(degree, int) or not 2 <= degree <= 8:
            raise CandidateParseError("degree must be from 2 to 8")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
            raise CandidateParseError("curve coefficients must be integers")
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in point)
        ):
            raise CandidateParseError("point must be an integer pair")
        if point[1] == 0:
            raise CandidateParseError("tangent must be nonvertical")
        return degree, a, b, point[0], point[1]
