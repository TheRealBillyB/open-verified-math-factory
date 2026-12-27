from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase


@register_verifier
class TriangulatedSurfaceVerifier(SpecVerifierBase):
    verifier_id = "msc55_triangulated_surface_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        vertices, edges, faces = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "euler_characteristic",
            "genus",
            "betti_numbers",
        }:
            raise CandidateParseError(
                "candidate must contain euler_characteristic, genus, betti_numbers"
            )
        if any(
            isinstance(candidate[key], bool) or not isinstance(candidate[key], int)
            for key in ("euler_characteristic", "genus")
        ):
            raise CandidateParseError("Euler characteristic and genus must be integers")
        betti = candidate["betti_numbers"]
        if (
            not isinstance(betti, list)
            or len(betti) != 3
            or any(isinstance(value, bool) or not isinstance(value, int) for value in betti)
        ):
            raise CandidateParseError("betti_numbers must be three integers")
        if 3 * faces != 2 * edges:
            raise CandidateParseError("faces and edges do not form a closed triangulation")
        euler = vertices - edges + faces
        if euler > 2 or euler % 2:
            raise CandidateParseError("invalid Euler characteristic for an orientable surface")
        genus = (2 - euler) // 2
        expected = {
            "euler_characteristic": euler,
            "genus": genus,
            "betti_numbers": [1, 2 * genus, 1],
        }
        if candidate != expected:
            raise CandidateParseError("candidate has incorrect surface invariants")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("triangulation_checked", "euler_genus_betti_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "triangulated_surface_invariants":
            raise CandidateParseError("unexpected task_type for surface verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        if not all(inputs.get(key) is True for key in ("connected", "closed", "orientable")):
            raise CandidateParseError("surface must be connected, closed, orientable")
        values = []
        for key in ("vertices", "edges", "faces"):
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100_000:
                raise CandidateParseError(f"{key} must be a positive integer")
            values.append(value)
        return values[0], values[1], values[2]
