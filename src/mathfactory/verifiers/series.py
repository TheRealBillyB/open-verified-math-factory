from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_rational
from .spec_base import SpecVerifierBase


@register_verifier
class RationalSeriesSumVerifier(SpecVerifierBase):
    verifier_id = "msc40_rational_series_sum_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        weights = self._parse_spec(spec)
        candidate = parse_exact_rational(candidate_answer)
        expected = Fraction(0)
        for shift, weight in enumerate(weights):
            harmonic = sum(
                (Fraction(1, value) for value in range(1, shift + 1)),
                Fraction(0),
            )
            expected -= weight * harmonic
        if candidate != expected:
            raise CandidateParseError("candidate does not match the exact series sum")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("series_converges", "telescoping_sum_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "rational_series_sum":
            raise CandidateParseError("unexpected task_type for series verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        weights = inputs.get("weights")
        if (
            not isinstance(weights, list)
            or not 2 <= len(weights) <= 12
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not -100 <= value <= 100
                or value == 0
                for value in weights
            )
        ):
            raise CandidateParseError("weights must be nonzero bounded integers")
        if sum(weights) != 0:
            raise CandidateParseError("series must converge by zero weight sum")
        return list(weights)
