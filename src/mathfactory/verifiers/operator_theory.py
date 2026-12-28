from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_value


@register_verifier
class RayleighQuotientVerifier(SpecVerifierBase):
    verifier_id = "msc47_rayleigh_quotient_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        matrix, vector = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "rayleigh",
            "residual_squared",
            "is_eigenvector",
        }:
            raise CandidateParseError(
                "candidate must contain rayleigh, residual_squared, is_eigenvector"
            )
        rayleigh = fraction_value(candidate["rayleigh"], label="rayleigh")
        residual_squared = fraction_value(candidate["residual_squared"], label="residual_squared")
        if not isinstance(candidate["is_eigenvector"], bool):
            raise CandidateParseError("is_eigenvector must be boolean")
        size = len(vector)
        norm_squared = sum(value * value for value in vector)
        product = [
            sum(matrix[row][column] * vector[column] for column in range(size))
            for row in range(size)
        ]
        expected_rayleigh = Fraction(
            sum(vector[index] * product[index] for index in range(size)),
            norm_squared,
        )
        expected_residual = sum(
            (product[index] - expected_rayleigh * vector[index]) ** 2 for index in range(size)
        )
        if rayleigh != expected_rayleigh:
            raise CandidateParseError("incorrect Rayleigh quotient")
        if residual_squared != expected_residual:
            raise CandidateParseError("incorrect residual norm")
        if candidate["is_eigenvector"] != (expected_residual == 0):
            raise CandidateParseError("incorrect eigenvector classification")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("rayleigh_quotient_verified", "residual_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[list[int]], list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "rayleigh_quotient":
            raise CandidateParseError("unexpected task_type for operator verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        matrix = inputs.get("matrix")
        vector = inputs.get("vector")
        if (
            not isinstance(matrix, list)
            or not 2 <= len(matrix) <= 7
            or any(not isinstance(row, list) or len(row) != len(matrix) for row in matrix)
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for row in matrix
                for value in row
            )
        ):
            raise CandidateParseError("matrix must be a bounded square integer matrix")
        if any(
            matrix[row][column] != matrix[column][row]
            for row in range(len(matrix))
            for column in range(len(matrix))
        ):
            raise CandidateParseError("operator matrix must be symmetric")
        if (
            not isinstance(vector, list)
            or len(vector) != len(matrix)
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in vector
            )
            or not any(vector)
        ):
            raise CandidateParseError("vector must be a nonzero integer vector")
        return matrix, vector
