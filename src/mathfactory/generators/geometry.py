from __future__ import annotations

import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _triangle_steps(points: list[list[int]], cross: int) -> tuple[str, ...]:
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


@register_generator
class TriangleAreaGenerator:
    generator_id = "msc51_triangle_area_v1"
    verifier_id = "msc51_triangle_area_verifier_v1"
    msc_codes = ("51M04",)
    msc_primary = "51"
    branch_name = "triangle_geometry"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc51_triangle_area_family"
    seed_scope = "msc51_triangle_area_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 2 + difficulty
        while True:
            points = [[rng.randint(-bound, bound), rng.randint(-bound, bound)] for _ in range(3)]
            (x0, y0), (x1, y1), (x2, y2) = points
            cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if cross != 0:
                break
        spec = {
            "spec_version": 1,
            "task_type": "triangle_double_area",
            "inputs": {"points": points},
            "answer_schema": {"kind": "exact_int", "minimum": 1},
        }
        structure_key = f"triangle_double_area:points={tuple(sorted(tuple(p) for p in points))}"
        return spec, str(abs(cross)), _triangle_steps(points, cross), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        points = spec["inputs"]["points"]
        return (
            f"Find twice the area of the triangle with vertices {points}. Return an exact integer."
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
class TriangleAreaWordProblemGenerator(TriangleAreaGenerator):
    generator_id = "msc51_triangle_area_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        points = spec["inputs"]["points"]
        return (
            "A triangular plot has corner coordinates "
            f"{points}. Find twice its area as an exact integer."
        )
