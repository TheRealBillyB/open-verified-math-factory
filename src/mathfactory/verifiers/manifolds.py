from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text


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


@register_verifier
class ClosedSurfaceClassificationVerifier(L3SpecVerifierBase):
    verifier_id = "msc57_surface_classification_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "closed_surface_classification":
            raise CandidateParseError("unexpected task_type for surface verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        vertices = inputs.get("vertices")
        edges = inputs.get("edges")
        faces = inputs.get("faces")
        orientable = inputs.get("orientable")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (vertices, edges, faces)
        ) or not isinstance(orientable, bool):
            raise CandidateParseError("invalid cell-complex data")
        euler = vertices - edges + faces
        if orientable:
            if euler > 2 or euler % 2:
                raise CandidateParseError("invalid orientable surface Euler data")
            genus = (2 - euler) // 2
            crosscap = 0
        else:
            if euler > 1:
                raise CandidateParseError("invalid non-orientable surface Euler data")
            genus = 0
            crosscap = 2 - euler
        classification = _classification(orientable, genus, crosscap)
        answer = {
            "euler_characteristic": euler,
            "orientable": orientable,
            "genus": genus,
            "crosscap": crosscap,
            "classification": classification,
        }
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
        return answer, steps
