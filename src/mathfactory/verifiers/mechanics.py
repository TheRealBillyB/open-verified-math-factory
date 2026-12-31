from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


def _parse_matrix(raw: object, size: int) -> sp.Matrix:
    if (
        not isinstance(raw, list)
        or len(raw) != size
        or any(not isinstance(row, list) or len(row) != size for row in raw)
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not -1_000_000 <= value <= 1_000_000
            for row in raw
            for value in row
        )
    ):
        raise CandidateParseError("matrix must be a bounded square integer matrix")
    return sp.Matrix(raw)


@register_verifier
class NormalModeFrequenciesVerifier(SpecVerifierBase):
    verifier_id = "msc70_normal_mode_frequencies_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        mass, stiffness = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"frequencies_squared"}:
            raise CandidateParseError("candidate must contain frequencies_squared")
        raw_frequencies = candidate["frequencies_squared"]
        if not isinstance(raw_frequencies, list):
            raise CandidateParseError("frequencies_squared must be a list")
        frequencies = [fraction_value(value, label="frequency") for value in raw_frequencies]
        if frequencies != sorted(frequencies):
            raise CandidateParseError("frequencies must be sorted increasingly")
        symbol = sp.Symbol("lambda")
        polynomial = sp.Poly((stiffness - symbol * mass).det(), symbol)
        roots = sp.roots(polynomial, symbol)
        expected = []
        for root, multiplicity in roots.items():
            if not root.is_Rational:
                raise CandidateParseError("normal-mode frequencies must be rational")
            expected.extend([Fraction(int(root.p), int(root.q))] * multiplicity)
        expected.sort()
        if len(frequencies) != len(expected) or frequencies != expected:
            raise CandidateParseError("candidate frequencies do not match the modes")
        expected_steps = (
            step_text(
                "generalized_characteristic_polynomial",
                polynomial=sp.sstr(polynomial.as_expr()),
            ),
            step_text(
                "normal_mode_frequencies",
                frequencies=[fraction_text(value) for value in expected],
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("generalized_eigenproblem_solved", "frequencies_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[sp.Matrix, sp.Matrix]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "normal_mode_frequencies":
            raise CandidateParseError("unexpected task_type for mechanics verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_mass = inputs.get("mass")
        raw_stiffness = inputs.get("stiffness")
        if not isinstance(raw_mass, list) or not 2 <= len(raw_mass) <= 5:
            raise CandidateParseError("mass must be a square matrix of size 2..5")
        size = len(raw_mass)
        mass = _parse_matrix(raw_mass, size)
        stiffness = _parse_matrix(raw_stiffness, size)
        if mass != mass.T or stiffness != stiffness.T:
            raise CandidateParseError("mass and stiffness must be symmetric")
        if mass.det() == 0:
            raise CandidateParseError("mass matrix must be nonsingular")
        return mass, stiffness
