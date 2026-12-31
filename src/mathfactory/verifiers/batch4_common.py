from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase
from .wave2_common import parse_bounded_fraction


def step_text(operation: str, **values: Any) -> str:
    import json

    return json.dumps({"step": operation, **values}, sort_keys=True, separators=(",", ":"))


def _normalize(value: object) -> object:
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("number", Fraction(value))
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is not None:
            return ("number", parsed)
        return ("string", value)
    if isinstance(value, list):
        return ("list", tuple(_normalize(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((key, _normalize(item)) for key, item in value.items())),
        )
    raise CandidateParseError("answer contains a non-exact JSON value")


def assert_json_equal(candidate: object, expected: object, *, label: str) -> None:
    if _normalize(candidate) != _normalize(expected):
        raise CandidateParseError(f"{label} does not match")


def verify_optional_steps(
    steps: Sequence[str] | None,
    expected_steps: Sequence[str],
) -> tuple[VerificationLevel, tuple[str, ...]]:
    if not steps:
        return VerificationLevel.L2_ANSWER_SYMBOLIC, ()
    if isinstance(steps, str) or len(steps) != len(expected_steps):
        raise CandidateParseError("step count does not match the derivation")
    for index, (supplied, expected) in enumerate(zip(steps, expected_steps, strict=True)):
        try:
            supplied_value = parse_json_answer(supplied)
            expected_value = parse_json_answer(expected)
        except CandidateParseError as exc:
            raise CandidateParseError(f"step {index} is not valid canonical JSON") from exc
        assert_json_equal(
            supplied_value,
            expected_value,
            label=f"step {index}",
        )
    return VerificationLevel.L3_STEPS_SYMBOLIC, ("steps_parsed", "steps_verified")


class L3SpecVerifierBase(SpecVerifierBase):
    """Verify an answer at L2, or its canonical derivation steps at L3."""

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        raise NotImplementedError

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        expected_answer, expected_steps = self.derive_solution(spec)
        candidate = parse_json_answer(candidate_answer)
        assert_json_equal(candidate, expected_answer, label="candidate answer")
        checks = ["answer_verified"]
        if steps:
            if isinstance(steps, str) or len(steps) != len(expected_steps):
                raise CandidateParseError("step count does not match the derivation")
            for index, (supplied, expected) in enumerate(zip(steps, expected_steps, strict=True)):
                try:
                    supplied_value = parse_json_answer(supplied)
                    expected_value = parse_json_answer(expected)
                except CandidateParseError as exc:
                    raise CandidateParseError(f"step {index} is not valid canonical JSON") from exc
                assert_json_equal(
                    supplied_value,
                    expected_value,
                    label=f"step {index}",
                )
            checks.extend(("steps_parsed", "steps_verified"))
            level = VerificationLevel.L3_STEPS_SYMBOLIC
        else:
            level = VerificationLevel.L2_ANSWER_SYMBOLIC
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=checks,
        )
