from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expressions_equivalent,
    parse_json_answer,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import exact_constant


@register_verifier
class StressInvariantsVerifier(SpecVerifierBase):
    verifier_id = "msc74_stress_invariants_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        tensor = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "invariants",
            "hydrostatic",
            "von_mises",
        }:
            raise CandidateParseError("candidate must contain invariants, hydrostatic, von_mises")
        raw_invariants = candidate["invariants"]
        if not isinstance(raw_invariants, list) or len(raw_invariants) != 3:
            raise CandidateParseError("invariants must contain I1, I2, I3")
        invariants = [exact_constant(value, label="invariant") for value in raw_invariants]
        hydrostatic = exact_constant(candidate["hydrostatic"], label="hydrostatic")
        von_mises = exact_constant(candidate["von_mises"], label="von_mises")

        if len(tensor) == 2:
            sxx, sxy = tensor[0]
            _, syy = tensor[1]
            expected_invariants = [
                sp.Integer(sxx + syy),
                sp.Integer(sxx * syy - sxy * sxy),
                sp.Integer(0),
            ]
            von_mises_squared = sxx * sxx - sxx * syy + syy * syy + 3 * sxy * sxy
        else:
            sxx, sxy, sxz = tensor[0]
            _, syy, syz = tensor[1]
            _, _, szz = tensor[2]
            expected_invariants = [
                sp.Integer(sxx + syy + szz),
                sp.Integer(sxx * syy + sxx * szz + syy * szz - sxy * sxy - sxz * sxz - syz * syz),
                sp.Integer(
                    sxx * syy * szz
                    + 2 * sxy * sxz * syz
                    - sxx * syz * syz
                    - syy * sxz * sxz
                    - szz * sxy * sxy
                ),
            ]
            von_mises_squared = (
                (sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2
            ) // 2 + 3 * (sxy * sxy + sxz * sxz + syz * syz)
        expected_hydrostatic = sp.Rational(expected_invariants[0], 3)
        for supplied, expected in zip(invariants, expected_invariants, strict=True):
            if not expressions_equivalent(supplied, expected):
                raise CandidateParseError("incorrect principal invariant")
        if not expressions_equivalent(hydrostatic, expected_hydrostatic):
            raise CandidateParseError("incorrect hydrostatic stress")
        if not expressions_equivalent(von_mises, sp.sqrt(von_mises_squared)):
            raise CandidateParseError("incorrect von Mises stress")
        expected_steps = (
            step_text(
                "principal_invariants",
                invariants=[str(value) for value in expected_invariants],
            ),
            step_text(
                "derived_stress",
                hydrostatic=sp.sstr(expected_hydrostatic),
                von_mises=sp.sstr(sp.sqrt(von_mises_squared)),
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("stress_invariants_verified", "von_mises_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "stress_invariants":
            raise CandidateParseError("unexpected task_type for stress verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        tensor = inputs.get("tensor")
        if not isinstance(tensor, list) or len(tensor) not in (2, 3):
            raise CandidateParseError("tensor must be 2x2 or 3x3")
        size = len(tensor)
        if any(not isinstance(row, list) or len(row) != size for row in tensor):
            raise CandidateParseError("stress tensor must be square")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not -1000 <= value <= 1000
            for row in tensor
            for value in row
        ):
            raise CandidateParseError("stress entries must be bounded integers")
        if any(
            tensor[row][column] != tensor[column][row]
            for row in range(size)
            for column in range(size)
        ):
            raise CandidateParseError("stress tensor must be symmetric")
        return [list(row) for row in tensor]
