from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_int
from .spec_base import SpecVerifierBase


@register_verifier
class TriangleAreaVerifier(SpecVerifierBase):
    verifier_id = "msc51_triangle_area_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        points = self._parse_spec(spec)
        (x0, y0), (x1, y1), (x2, y2) = points
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if cross == 0:
            raise CandidateParseError("triangle vertices must be non-collinear")
        candidate = parse_exact_int(candidate_answer)
        if candidate != abs(cross):
            raise CandidateParseError("candidate does not equal twice the area")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("triangle_non_collinear", "area_matches"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[tuple[int, int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "triangle_double_area":
            raise CandidateParseError("unexpected task_type for triangle verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_points = inputs.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 3:
            raise CandidateParseError("points must contain three vertices")
        points: list[tuple[int, int]] = []
        for raw in raw_points:
            if not isinstance(raw, list) or len(raw) != 2:
                raise CandidateParseError("each point must be [x, y]")
            x, y = raw
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (x, y)):
                raise CandidateParseError("point coordinates must be integers")
            points.append((x, y))
        return points
