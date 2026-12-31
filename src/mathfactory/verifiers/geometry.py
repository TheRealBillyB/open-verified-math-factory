from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_int
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _triangle_steps(points: list[tuple[int, int]], cross: int) -> tuple[str, ...]:
    (x0, y0), (x1, y1), (x2, y2) = points
    return (
        step_text(
            "edge_vectors",
            origin=[x0, y0],
            vectors=[[x1 - x0, y1 - y0], [x2 - x0, y2 - y0]],
        ),
        step_text("cross_product", value=cross),
        step_text("twice_area", value=abs(cross)),
    )


@register_verifier
class TriangleAreaVerifier(SpecVerifierBase):
    verifier_id = "msc51_triangle_area_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        points = self._parse_spec(spec)
        (x0, y0), (x1, y1), (x2, y2) = points
        cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if cross == 0:
            raise CandidateParseError("triangle vertices must be non-collinear")
        candidate = parse_exact_int(candidate_answer)
        if candidate != abs(cross):
            raise CandidateParseError("candidate does not equal twice the area")
        level, step_checks = verify_optional_steps(steps, _triangle_steps(points, cross))
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("triangle_non_collinear", "area_matches", *step_checks),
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
