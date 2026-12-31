from __future__ import annotations

import json
import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _surface_steps(vertices: int, edges: int, faces: int, genus: int) -> tuple[str, ...]:
    euler = vertices - edges + faces
    return (
        step_text(
            "euler_characteristic",
            vertices=vertices,
            edges=edges,
            faces=faces,
            value=euler,
        ),
        step_text(
            "genus_betti",
            genus=genus,
            betti_numbers=[1, 2 * genus, 1],
        ),
    )


@register_generator
class TriangulatedSurfaceGenerator:
    generator_id = "msc55_triangulated_surface_v1"
    verifier_id = "msc55_triangulated_surface_verifier_v1"
    msc_codes = ("55N10",)
    msc_primary = "55"
    branch_name = "algebraic_topology"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc55_triangulated_surface_family"
    seed_scope = "msc55_triangulated_surface_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        genus = difficulty // 3
        vertices = 4 + 6 * genus + rng.randint(0, 6 + 2 * difficulty)
        faces = 2 * vertices - 4 + 4 * genus
        edges = 3 * vertices - 6 + 6 * genus
        euler = vertices - edges + faces
        spec = {
            "spec_version": 1,
            "task_type": "triangulated_surface_invariants",
            "inputs": {
                "vertices": vertices,
                "edges": edges,
                "faces": faces,
                "connected": True,
                "closed": True,
                "orientable": True,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["euler_characteristic", "genus", "betti_numbers"],
            },
        }
        answer = json.dumps(
            {
                "euler_characteristic": euler,
                "genus": genus,
                "betti_numbers": [1, 2 * genus, 1],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"triangulated_surface:V={vertices}:E={edges}:F={faces}"
        return spec, answer, _surface_steps(vertices, edges, faces, genus), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A connected closed orientable triangulated surface has "
            f"V = {values['vertices']}, E = {values['edges']}, and "
            f"F = {values['faces']}. Return a JSON object with keys "
            "euler_characteristic, genus, and betti_numbers (the list "
            "[b0, b1, b2] over Q)."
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
class TriangulatedSurfaceWordProblemGenerator(TriangulatedSurfaceGenerator):
    generator_id = "msc55_triangulated_surface_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A closed connected orientable surface is built from a triangular "
            f"mesh with {values['vertices']} vertices, {values['edges']} edges, "
            f"and {values['faces']} triangular faces. Using Euler characteristic "
            "and rational homology, return JSON with keys euler_characteristic, "
            "genus, and betti_numbers=[b0, b1, b2]."
        )
