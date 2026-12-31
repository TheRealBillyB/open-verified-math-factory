from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


@register_verifier
class RayleighQuotientVerifier(SpecVerifierBase):
    verifier_id = "msc47_rayleigh_quotient_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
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
        residual_vector = [
            product[index] - expected_rayleigh * vector[index] for index in range(size)
        ]
        product_norm_squared = sum(Fraction(value * value) for value in product)
        rayleigh_squared_norm = expected_rayleigh * expected_rayleigh * norm_squared
        variational_identity = product_norm_squared - rayleigh_squared_norm == expected_residual
        expected_steps = (
            step_text(
                "operator_action",
                product=product,
                norm_squared=norm_squared,
                quadratic_form=sum(vector[index] * product[index] for index in range(size)),
            ),
            step_text(
                "rayleigh_quotient",
                numerator=sum(vector[index] * product[index] for index in range(size)),
                denominator=norm_squared,
                rayleigh=fraction_text(expected_rayleigh),
                residual_vector=[fraction_text(value) for value in residual_vector],
            ),
            step_text(
                "variational_check",
                product_norm_squared=fraction_text(product_norm_squared),
                rayleigh_squared_norm=fraction_text(rayleigh_squared_norm),
                residual_squared=fraction_text(expected_residual),
                identity_verified=variational_identity,
            ),
            step_text(
                "eigenvector_check",
                is_eigenvector=expected_residual == 0,
                eigenvalue=(fraction_text(expected_rayleigh) if expected_residual == 0 else None),
            ),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=(
                "rayleigh_quotient_verified",
                "residual_verified",
                *step_checks,
            ),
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
