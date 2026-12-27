from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_rational
from .spec_base import SpecVerifierBase


@register_verifier
class NewtonIterationVerifier(SpecVerifierBase):
    verifier_id = "msc65_newton_iteration_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        power, radicand, initial, iterations = self._parse_spec(spec)
        candidate = parse_exact_rational(candidate_answer)
        value = Fraction(initial)
        for _ in range(iterations):
            derivative = power * value ** (power - 1)
            if derivative == 0:
                raise CandidateParseError("Newton derivative is zero")
            value -= (value**power - radicand) / derivative
        if candidate != value:
            raise CandidateParseError("candidate does not match the Newton iterates")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("newton_recurrence_verified", "exact_arithmetic_used"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "newton_iteration":
            raise CandidateParseError("unexpected task_type for Newton verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        values = []
        for key, minimum, maximum in (
            ("power", 2, 8),
            ("radicand", 2, 1000),
            ("initial", 1, 100),
            ("iterations", 1, 6),
        ):
            value = inputs.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise CandidateParseError(f"{key} is outside the supported range")
            values.append(value)
        return values[0], values[1], values[2], values[3]
