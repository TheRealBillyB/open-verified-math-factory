from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _game_steps(matrix: list[list[int]]) -> tuple[str, ...]:
    row_minima = [min(row) for row in matrix]
    column_maxima = [max(matrix[row][column] for row in range(2)) for column in range(2)]
    value = max(row_minima)
    return (
        step_text(
            "row_minima_column_maxima",
            row_minima=row_minima,
            column_maxima=column_maxima,
            maximin=value,
            minimax=min(column_maxima),
        ),
        step_text(
            "saddle_point",
            value=value,
            row=row_minima.index(value),
            column=column_maxima.index(value),
        ),
    )


@register_verifier
class ZeroSumGameVerifier(SpecVerifierBase):
    verifier_id = "msc91_zero_sum_saddle_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        matrix = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "value",
            "row",
            "column",
        }:
            raise CandidateParseError("candidate must contain value, row, and column")
        value = candidate["value"]
        row = candidate["row"]
        column = candidate["column"]
        if any(
            isinstance(item, bool) or not isinstance(item, int) for item in (value, row, column)
        ):
            raise CandidateParseError("value, row, and column must be integers")
        if row not in (0, 1) or column not in (0, 1):
            raise CandidateParseError("row and column must be 0 or 1")

        row_minima = [min(row_values) for row_values in matrix]
        column_maxima = [max(matrix[r][c] for r in range(2)) for c in range(2)]
        maximin = max(row_minima)
        minimax = min(column_maxima)
        if maximin != minimax:
            raise CandidateParseError("game has no pure saddle point")
        if value != maximin or matrix[row][column] != value:
            raise CandidateParseError("candidate is not a saddle point")
        if row_minima[row] != value or column_maxima[column] != value:
            raise CandidateParseError("candidate strategies are not optimal")
        level, step_checks = verify_optional_steps(steps, _game_steps(matrix))
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("saddle_exists", "candidate_saddle_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "zero_sum_saddle":
            raise CandidateParseError("unexpected task_type for game verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        matrix = inputs.get("payoff")
        if (
            not isinstance(matrix, list)
            or len(matrix) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
        ):
            raise CandidateParseError("payoff must be a 2x2 matrix")
        if any(
            isinstance(value, bool) or not isinstance(value, int) for row in matrix for value in row
        ):
            raise CandidateParseError("payoff entries must be integers")
        return matrix
