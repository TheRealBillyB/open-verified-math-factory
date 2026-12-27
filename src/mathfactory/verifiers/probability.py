from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_rational
from .spec_base import SpecVerifierBase


@register_verifier
class ExpectationVerifier(SpecVerifierBase):
    verifier_id = "msc60_expectation_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        outcomes = self._parse_spec(spec)
        total_weight = sum(weight for _, weight in outcomes)
        expected = Fraction(
            sum(value * weight for value, weight in outcomes),
            total_weight,
        )
        candidate = parse_exact_rational(candidate_answer)
        if candidate != expected:
            raise CandidateParseError("candidate does not equal the exact expectation")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("distribution_valid", "expectation_matches"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[tuple[int, int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "finite_expectation":
            raise CandidateParseError("unexpected task_type for expectation verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_outcomes = inputs.get("outcomes")
        if not isinstance(raw_outcomes, list) or not 1 <= len(raw_outcomes) <= 10:
            raise CandidateParseError("outcomes must be a list of 1 to 10 entries")
        outcomes: list[tuple[int, int]] = []
        for raw in raw_outcomes:
            if not isinstance(raw, list) or len(raw) != 2:
                raise CandidateParseError("each outcome must be [value, weight]")
            value, weight = raw
            if isinstance(value, bool) or not isinstance(value, int):
                raise CandidateParseError("outcome values must be integers")
            if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
                raise CandidateParseError("outcome weights must be positive integers")
            outcomes.append((value, weight))
        return outcomes
