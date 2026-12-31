from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _topology_steps(intervals: list[dict[str, Any]]) -> tuple[str, ...]:
    endpoints = sorted({value for item in intervals for value in (item["left"], item["right"])})
    point_rows = []
    for point in endpoints:
        included = any(
            item["left"] < point < item["right"]
            or (point == item["left"] and item["left_closed"])
            or (point == item["right"] and item["right_closed"])
            for item in intervals
        )
        point_rows.append({"point": point, "included": included})
    segment_rows = []
    for left, right in zip(endpoints, endpoints[1:], strict=False):
        midpoint = Fraction(left + right, 2)
        included = any(item["left"] < midpoint < item["right"] for item in intervals)
        segment_rows.append({"left": left, "right": right, "included": included})
    return (
        step_text(
            "endpoint_membership",
            points=point_rows,
            segments=segment_rows,
        ),
        step_text("topology_classification", **_classify(intervals)),
    )


def _classify(intervals: list[dict[str, Any]]) -> dict[str, bool]:
    endpoints = sorted({value for item in intervals for value in (item["left"], item["right"])})

    def included_point(point: int) -> bool:
        return any(
            item["left"] < point < item["right"]
            or (point == item["left"] and item["left_closed"])
            or (point == item["right"] and item["right_closed"])
            for item in intervals
        )

    def included_segment(left: int, right: int) -> bool:
        midpoint = Fraction(left + right, 2)
        return any(item["left"] < midpoint < item["right"] for item in intervals)

    point_membership = {point: included_point(point) for point in endpoints}
    segment_membership = {
        (left, right): included_segment(left, right)
        for left, right in zip(endpoints, endpoints[1:], strict=False)
    }
    is_open = True
    is_closed = True
    for index, point in enumerate(endpoints):
        touches_left = segment_membership[(endpoints[index - 1], point)] if index > 0 else False
        touches_right = (
            segment_membership[(point, endpoints[index + 1])]
            if index + 1 < len(endpoints)
            else False
        )
        if point_membership[point]:
            is_open = is_open and touches_left and touches_right
        elif touches_left or touches_right:
            is_closed = False
    return {"open": is_open, "closed": is_closed, "compact": is_closed}


@register_verifier
class IntervalTopologyVerifier(SpecVerifierBase):
    verifier_id = "msc54_interval_topology_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        intervals = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "open",
            "closed",
            "compact",
        }:
            raise CandidateParseError("candidate must contain open, closed, compact")
        if any(not isinstance(candidate[key], bool) for key in candidate):
            raise CandidateParseError("topological classifications must be boolean")
        expected = _classify(intervals)
        if candidate != expected:
            raise CandidateParseError("candidate has incorrect topology")
        level, step_checks = verify_optional_steps(steps, _topology_steps(intervals))
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("endpoint_membership_analyzed", "topology_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "interval_topology":
            raise CandidateParseError("unexpected task_type for topology verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_intervals = inputs.get("intervals")
        if not isinstance(raw_intervals, list) or not 1 <= len(raw_intervals) <= 20:
            raise CandidateParseError("intervals must be a list of length 1..20")
        intervals = []
        for raw in raw_intervals:
            if not isinstance(raw, Mapping) or set(raw) != {
                "left",
                "right",
                "left_closed",
                "right_closed",
            }:
                raise CandidateParseError("invalid interval record")
            left = raw["left"]
            right = raw["right"]
            if any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not -10_000 <= value <= 10_000
                for value in (left, right)
            ):
                raise CandidateParseError("interval endpoints must be bounded integers")
            if left >= right:
                raise CandidateParseError("intervals must have positive length")
            if not isinstance(raw["left_closed"], bool) or not isinstance(
                raw["right_closed"], bool
            ):
                raise CandidateParseError("endpoint closure flags must be boolean")
            intervals.append(dict(raw))
        return intervals
