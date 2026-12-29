from __future__ import annotations

import random
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


def _classification(orientable: bool, genus: int, crosscap: int) -> str:
    if orientable:
        if genus == 0:
            return "sphere"
        if genus == 1:
            return "torus"
        return f"connected_sum_of_{genus}_tori"
    if crosscap == 1:
        return "real_projective_plane"
    if crosscap == 2:
        return "klein_bottle"
    return f"connected_sum_of_{crosscap}_projective_planes"


@register_generator
class ClosedSurfaceClassificationGenerator(L3SpecGenerator):
    generator_id = "msc57_surface_classification_v1"
    verifier_id = "msc57_surface_classification_verifier_v1"
    msc_codes = ("57N15", "57M20")
    msc_primary = "57"
    branch_name = "manifolds_cell_complexes"
    framing_type = "symbolic"
    structure_family = "msc57_surface_classification_family"
    seed_scope = "msc57_surface_classification_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        tori = rng.randint(0, 100 + 20 * difficulty)
        projective = rng.randint(0, 100 + 20 * difficulty)
        subdivision = rng.randint(0, 1000 + 50 * difficulty)
        vertices = 1 + subdivision
        edges = 2 * tori + projective + 2 * subdivision
        faces = 1 + subdivision
        orientable = projective == 0
        euler = vertices - edges + faces
        if orientable:
            genus = tori
            crosscap = 0
        else:
            genus = 0
            crosscap = projective + 2 * tori
        classification = _classification(orientable, genus, crosscap)
        spec = {
            "spec_version": 1,
            "task_type": "closed_surface_classification",
            "inputs": {
                "vertices": vertices,
                "edges": edges,
                "faces": faces,
                "orientable": orientable,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "euler_characteristic",
                    "orientable",
                    "genus",
                    "crosscap",
                    "classification",
                ],
            },
        }
        answer = json_answer(
            {
                "euler_characteristic": euler,
                "orientable": orientable,
                "genus": genus,
                "crosscap": crosscap,
                "classification": classification,
            }
        )
        steps = (
            step_text("euler_characteristic", value=euler),
            step_text(
                "surface_invariants",
                orientable=orientable,
                genus=genus,
                crosscap=crosscap,
            ),
            step_text("classification", value=classification),
        )
        structure_key = (
            f"surface_classification:V={vertices}:E={edges}:F={faces}:orientable={orientable}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A closed connected surface has a CW structure with "
            f"V = {values['vertices']}, E = {values['edges']}, and "
            f"F = {values['faces']}. Its orientability flag is "
            f"{values['orientable']} (true for orientable, false for "
            "non-orientable). Compute the Euler characteristic V-E+F, the "
            "orientable genus g (0 if non-orientable), the non-orientable "
            "crosscap number k (0 if orientable), and the standard "
            "classification. Return a JSON object with keys "
            "euler_characteristic, orientable, genus, crosscap, and "
            "classification (sphere, torus, connected_sum_of_{g}_tori, "
            "real_projective_plane, klein_bottle, or "
            "connected_sum_of_{k}_projective_planes)."
        )


@register_generator
class ClosedSurfaceClassificationWordProblemGenerator(ClosedSurfaceClassificationGenerator):
    generator_id = "msc57_surface_classification_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        orientation = "orientable" if values["orientable"] else "non-orientable"
        return (
            "A closed connected 2-manifold has a finite CW decomposition "
            f"with {values['vertices']} vertices, {values['edges']} edges, "
            f"and {values['faces']} faces. It is {orientation}. Use "
            "chi = V-E+F and the classification of closed surfaces to find "
            "chi, the genus or crosscap number, and the surface name. Return "
            "JSON with keys euler_characteristic, orientable, genus (0 for "
            "non-orientable), crosscap (0 for orientable), and "
            "classification using the standard names sphere, torus, "
            "connected_sum_of_{g}_tori, real_projective_plane, "
            "klein_bottle, or connected_sum_of_{k}_projective_planes."
        )
