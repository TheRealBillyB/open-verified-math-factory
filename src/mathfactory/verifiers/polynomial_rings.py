from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _trim(values: list[int], prime: int) -> list[int]:
    result = [value % prime for value in values]
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _divmod_poly(
    dividend: list[int],
    divisor: list[int],
    prime: int,
) -> tuple[list[int], list[int]]:
    remainder = _trim(dividend, prime)
    divisor = _trim(divisor, prime)
    quotient = [0] * max(1, len(remainder) - len(divisor) + 1)
    while len(remainder) >= len(divisor) and remainder != [0]:
        shift = len(remainder) - len(divisor)
        coefficient = (remainder[-1] * pow(divisor[-1], -1, prime)) % prime
        quotient[shift] = coefficient
        for index, value in enumerate(divisor):
            remainder[index + shift] = (remainder[index + shift] - coefficient * value) % prime
        remainder = _trim(remainder, prime)
    return _trim(quotient, prime), remainder


def _monic_gcd(first: list[int], second: list[int], prime: int) -> list[int]:
    a, b = _trim(first, prime), _trim(second, prime)
    while b != [0]:
        _, remainder = _divmod_poly(a, b, prime)
        a, b = b, remainder
    inverse = pow(a[-1], -1, prime)
    return _trim([value * inverse for value in a], prime)


@register_verifier
class PolynomialRingDivisionVerifier(SpecVerifierBase):
    verifier_id = "msc16_polynomial_ring_division_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        prime, dividend, divisor = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "quotient",
            "remainder",
            "gcd",
        }:
            raise CandidateParseError("candidate must contain quotient, remainder, gcd")
        for key in ("quotient", "remainder", "gcd"):
            value = candidate[key]
            if (
                not isinstance(value, list)
                or not value
                or any(
                    isinstance(entry, bool) or not isinstance(entry, int) or not 0 <= entry < prime
                    for entry in value
                )
            ):
                raise CandidateParseError(f"{key} must be a nonzero coefficient list")
        quotient = _trim(candidate["quotient"], prime)
        remainder = _trim(candidate["remainder"], prime)
        gcd = _trim(candidate["gcd"], prime)
        expected_quotient, expected_remainder = _divmod_poly(dividend, divisor, prime)
        expected_gcd = _monic_gcd(dividend, divisor, prime)
        if quotient != expected_quotient or remainder != expected_remainder:
            raise CandidateParseError("incorrect polynomial quotient/remainder")
        if gcd != expected_gcd:
            raise CandidateParseError("incorrect monic gcd")
        expected_steps = (
            step_text(
                "polynomial_division",
                prime=prime,
                quotient=expected_quotient,
                remainder=expected_remainder,
            ),
            step_text("monic_gcd", prime=prime, gcd=expected_gcd),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("polynomial_division_verified", "polynomial_gcd_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[int], list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "polynomial_ring_division":
            raise CandidateParseError("unexpected task_type for polynomial-ring verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        prime = inputs.get("prime")
        dividend = inputs.get("dividend")
        divisor = inputs.get("divisor")
        if prime not in (2, 3, 5, 7, 11, 13) or isinstance(prime, bool):
            raise CandidateParseError("unsupported field characteristic")
        if (
            not isinstance(dividend, list)
            or not 1 <= len(dividend) <= 20
            or any(isinstance(value, bool) or not isinstance(value, int) for value in dividend)
        ):
            raise CandidateParseError("dividend must be a coefficient list")
        if (
            not isinstance(divisor, list)
            or not 2 <= len(divisor) <= 16
            or any(isinstance(value, bool) or not isinstance(value, int) for value in divisor)
            or divisor[-1] != 1
        ):
            raise CandidateParseError("divisor must be monic")
        return prime, _trim(dividend, prime), _trim(divisor, prime)
