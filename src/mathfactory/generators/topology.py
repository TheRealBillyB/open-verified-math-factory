from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _topology_steps(intervals: list[dict[str, Any]]) -> tuple[str, ...]:
    endpoints = sorted({value for item in intervals for value in (item["left"], item["right"])})
    point_rows = []
    for point in endpoints:
        included = False
        for item in intervals:
            if item["left"] < point < item["right"]:
                included = True
            if point == item["left"] and item["left_closed"]:
                included = True
            if point == item["right"] and item["right_closed"]:
                included = True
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

    def point_included(point: int) -> bool:
        for item in intervals:
            left = item["left"]
            right = item["right"]
            if left < point < right:
                return True
            if point == left and item["left_closed"]:
                return True
            if point == right and item["right_closed"]:
                return True
        return False

    def segment_included(left: int, right: int) -> bool:
        midpoint = Fraction(left + right, 2)
        return any(item["left"] < midpoint < item["right"] for item in intervals)

    included_points = {point: point_included(point) for point in endpoints}
    included_segments = {
        (left, right): segment_included(left, right)
        for left, right in zip(endpoints, endpoints[1:], strict=False)
    }
    is_open = True
    is_closed = True
    for index, point in enumerate(endpoints):
        left_segment = included_segments[(endpoints[index - 1], point)] if index > 0 else False
        right_segment = (
            included_segments[(point, endpoints[index + 1])]
            if index + 1 < len(endpoints)
            else False
        )
        if included_points[point]:
            if not (left_segment and right_segment):
                is_open = False
        elif left_segment or right_segment:
            is_closed = False
    return {"open": is_open, "closed": is_closed, "compact": is_closed}


def _interval_order_key(item: dict[str, Any]) -> tuple[int, int, bool, bool]:
    return (
        item["left"],
        item["right"],
        item["left_closed"],
        item["right_closed"],
    )


def _interval_key(intervals: list[dict[str, Any]]) -> tuple[tuple[int, int, bool, bool], ...]:
    return tuple(_interval_order_key(item) for item in intervals)


def _canonical_intervals(
    intervals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return sorted(intervals, key=_interval_order_key)


@register_generator
class IntervalTopologyGenerator:
    generator_id = "msc54_interval_topology_v1"
    verifier_id = "msc54_interval_topology_verifier_v1"
    msc_codes = ("54A10", "54D30")
    msc_primary = "54"
    branch_name = "general_topology"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc54_interval_topology_family"
    seed_scope = "msc54_interval_topology_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        count = 1 + difficulty // 2
        bound = 2 + difficulty // 2
        intervals = []
        for _ in range(count):
            left = rng.randint(-bound, bound)
            right = left + rng.randint(1, 3 + difficulty // 3)
            intervals.append(
                {
                    "left": left,
                    "right": right,
                    "left_closed": bool(rng.getrandbits(1)),
                    "right_closed": bool(rng.getrandbits(1)),
                }
            )
        intervals = _canonical_intervals(intervals)
        classification = _classify(intervals)
        spec = {
            "spec_version": 1,
            "task_type": "interval_topology",
            "inputs": {"intervals": intervals},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["open", "closed", "compact"],
                "elements": "boolean",
            },
        }
        answer = json.dumps(classification, sort_keys=True, separators=(",", ":"))
        structure_key = f"interval_topology:intervals={_interval_key(intervals)}"
        return spec, answer, _topology_steps(intervals), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        intervals = spec["inputs"]["intervals"]
        rendered = []
        for item in intervals:
            left_bracket = "[" if item["left_closed"] else "("
            right_bracket = "]" if item["right_closed"] else ")"
            rendered.append(f"{left_bracket}{item['left']}, {item['right']}{right_bracket}")
        return (
            "Let A be the union of the real intervals "
            + ", ".join(rendered)
            + " with the usual topology on R. Return a JSON object with keys "
            "open, closed, and compact, each set to true or false."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class IntervalTopologyWordProblemGenerator(IntervalTopologyGenerator):
    generator_id = "msc54_interval_topology_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        intervals = spec["inputs"]["intervals"]
        descriptions = []
        for item in intervals:
            left = "including" if item["left_closed"] else "excluding"
            right = "including" if item["right_closed"] else "excluding"
            descriptions.append(f"from {item['left']} ({left}) to {item['right']} ({right})")
        return (
            "A subset of the real line is the union of intervals "
            + "; ".join(descriptions)
            + ". In the usual topology, return a JSON object with keys open, "
            "closed, and compact, each true or false."
        )
