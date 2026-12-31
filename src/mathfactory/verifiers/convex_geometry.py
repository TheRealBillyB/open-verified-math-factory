from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_int
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _cross(origin: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def _convex_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(set(points))
    lower: list[tuple[int, int]] = []
    for point in ordered:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[int, int]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


@register_verifier
class ConvexHullAreaVerifier(SpecVerifierBase):
    verifier_id = "msc52_convex_hull_area_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        points = self._parse_spec(spec)
        candidate = parse_exact_int(candidate_answer)
        hull = _convex_hull(points)
        if len(hull) < 3:
            raise CandidateParseError("points must have a two-dimensional hull")
        twice_area = abs(
            sum(
                hull[index][0] * hull[(index + 1) % len(hull)][1]
                - hull[(index + 1) % len(hull)][0] * hull[index][1]
                for index in range(len(hull))
            )
        )
        if candidate != twice_area:
            raise CandidateParseError("candidate does not match the convex hull area")
        expected_steps = (
            step_text(
                "hull_vertices",
                value=[list(vertex) for vertex in hull],
            ),
            step_text("shoelace_area", twice_area=twice_area),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("hull_constructed", "shoelace_area_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[tuple[int, int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "convex_hull_double_area":
            raise CandidateParseError("unexpected task_type for hull verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_points = inputs.get("points")
        if not isinstance(raw_points, list) or not 3 <= len(raw_points) <= 30:
            raise CandidateParseError("points must be a list of length 3..30")
        points = []
        for raw in raw_points:
            if not isinstance(raw, list) or len(raw) != 2:
                raise CandidateParseError("each point must be [x, y]")
            x, y = raw
            if any(
                isinstance(value, bool) or not isinstance(value, int) or not -1000 <= value <= 1000
                for value in (x, y)
            ):
                raise CandidateParseError("point coordinates must be bounded integers")
            points.append((x, y))
        if len(set(points)) != len(points):
            raise CandidateParseError("points must be distinct")
        return points
