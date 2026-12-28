from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase


def _parse_matrix(raw: object, size: int) -> list[list[int]]:
    if (
        not isinstance(raw, list)
        or len(raw) != size
        or any(not isinstance(row, list) or len(row) != size for row in raw)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or not -1000 <= value <= 1000
            for row in raw
            for value in row
        )
    ):
        raise CandidateParseError("matrix must be a bounded square integer matrix")
    if sum(raw[index][index] for index in range(size)) != 0:
        raise CandidateParseError("matrix must be traceless")
    return [list(row) for row in raw]


@register_verifier
class LieBracketVerifier(SpecVerifierBase):
    verifier_id = "msc17_lie_bracket_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        first, second = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "bracket",
            "trace_form",
        }:
            raise CandidateParseError("candidate must contain bracket and trace_form")
        bracket = candidate["bracket"]
        trace_form = candidate["trace_form"]
        size = len(first)
        if (
            not isinstance(bracket, list)
            or len(bracket) != size
            or any(not isinstance(row, list) or len(row) != size for row in bracket)
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for row in bracket
                for value in row
            )
        ):
            raise CandidateParseError("bracket must be a square integer matrix")
        if isinstance(trace_form, bool) or not isinstance(trace_form, int):
            raise CandidateParseError("trace_form must be an integer")
        expected_bracket = [
            [
                sum(
                    first[row][k] * second[k][column] - second[row][k] * first[k][column]
                    for k in range(size)
                )
                for column in range(size)
            ]
            for row in range(size)
        ]
        expected_trace = sum(
            first[row][column] * second[column][row]
            for row in range(size)
            for column in range(size)
        )
        if bracket != expected_bracket:
            raise CandidateParseError("incorrect Lie bracket")
        if trace_form != expected_trace:
            raise CandidateParseError("incorrect trace form")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("lie_bracket_verified", "trace_form_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[list[int]], list[list[int]]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "lie_bracket_trace_form":
            raise CandidateParseError("unexpected task_type for Lie verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_a = inputs.get("A")
        raw_b = inputs.get("B")
        if not isinstance(raw_a, list) or not 2 <= len(raw_a) <= 5:
            raise CandidateParseError("A must be a square matrix of size 2..5")
        size = len(raw_a)
        return _parse_matrix(raw_a, size), _parse_matrix(raw_b, size)
