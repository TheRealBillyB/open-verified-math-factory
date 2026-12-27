from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_int
from .spec_base import SpecVerifierBase


@register_verifier
class IntervalUnionMeasureVerifier(SpecVerifierBase):
    verifier_id = "msc28_interval_union_measure_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        intervals = self._parse_spec(spec)
        candidate = parse_exact_int(candidate_answer)
        measure = 0
        current_start, current_end = intervals[0]
        for start, end in intervals[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                measure += current_end - current_start
                current_start, current_end = start, end
        measure += current_end - current_start
        if candidate != measure:
            raise CandidateParseError("candidate does not match the union measure")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("intervals_merged", "lebesgue_measure_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[tuple[int, int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "interval_union_measure":
            raise CandidateParseError("unexpected task_type for measure verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_intervals = inputs.get("intervals")
        if not isinstance(raw_intervals, list) or not 1 <= len(raw_intervals) <= 20:
            raise CandidateParseError("intervals must be a list of length 1..20")
        intervals = []
        for raw in raw_intervals:
            if not isinstance(raw, list) or len(raw) != 2:
                raise CandidateParseError("each interval must be [start, end]")
            start, end = raw
            if any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not -10_000 <= value <= 10_000
                for value in (start, end)
            ):
                raise CandidateParseError("interval endpoints must be integers")
            if start > end:
                raise CandidateParseError("interval start must not exceed its end")
            intervals.append((start, end))
        return sorted(intervals)
