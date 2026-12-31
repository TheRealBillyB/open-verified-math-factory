from __future__ import annotations

import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _cross(origin: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def _hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted(set(points))
    if len(ordered) <= 1:
        return ordered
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


@register_generator
class ConvexHullAreaGenerator:
    generator_id = "msc52_convex_hull_area_v1"
    verifier_id = "msc52_convex_hull_area_verifier_v1"
    msc_codes = ("52A10", "52C05")
    msc_primary = "52"
    branch_name = "convex_discrete_geometry"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc52_convex_hull_area_family"
    seed_scope = "msc52_convex_hull_area_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        count = 3 + difficulty // 2
        bound = 2 + difficulty
        point_set: set[tuple[int, int]] = set()
        while len(point_set) < count:
            point_set.add((rng.randint(-bound, bound), rng.randint(-bound, bound)))
        points = sorted(point_set)
        hull = _hull(points)
        twice_area = abs(
            sum(
                hull[index][0] * hull[(index + 1) % len(hull)][1]
                - hull[(index + 1) % len(hull)][0] * hull[index][1]
                for index in range(len(hull))
            )
        )
        if len(hull) < 3 or twice_area == 0:
            return self._build_spec(rng, difficulty)
        spec = {
            "spec_version": 1,
            "task_type": "convex_hull_double_area",
            "inputs": {"points": [list(point) for point in points]},
            "answer_schema": {"kind": "exact_int", "minimum": 1},
        }
        steps = (
            step_text(
                "hull_vertices",
                value=[list(vertex) for vertex in hull],
            ),
            step_text("shoelace_area", twice_area=twice_area),
        )
        structure_key = f"convex_hull_double_area:points={tuple(points)}"
        return spec, str(twice_area), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        points = spec["inputs"]["points"]
        return (
            f"Given the lattice points {points}, find twice the area of their "
            "convex hull. Return an exact integer."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="exact_int",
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
class ConvexHullAreaWordProblemGenerator(ConvexHullAreaGenerator):
    generator_id = "msc52_convex_hull_area_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        points = spec["inputs"]["points"]
        return (
            "A fence encloses the convex hull of the points "
            f"{points}. Find twice the fenced area as an exact integer."
        )
