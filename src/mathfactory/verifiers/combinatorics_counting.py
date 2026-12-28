from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_int
from .spec_base import SpecVerifierBase


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def _restricted_derangement(n: int, forbidden_count: int) -> int:
    return sum(
        (-1) ** fixed * math.comb(forbidden_count, fixed) * math.factorial(n - fixed)
        for fixed in range(forbidden_count + 1)
    )


def _inclusion_exclusion_count(limit: int, primes: list[int]) -> int:
    union = 0
    for mask in range(1, 1 << len(primes)):
        product = 1
        bits = 0
        for index, prime in enumerate(primes):
            if mask & (1 << index):
                product *= prime
                bits += 1
        term = limit // product
        union += term if bits % 2 else -term
    return limit - union


def _expected_count(mode: str, values: dict[str, object]) -> int:
    if mode == "multinomial":
        total = values["total"]
        parts = values["parts"]
        assert isinstance(total, int) and isinstance(parts, list)
        expected = math.factorial(total)
        for part in parts:
            assert isinstance(part, int)
            expected //= math.factorial(part)
        return expected
    if mode == "derangement":
        count = values["count"]
        forbidden_positions = values["forbidden_positions"]
        assert isinstance(count, int) and isinstance(forbidden_positions, list)
        return _restricted_derangement(count, len(forbidden_positions))
    limit = values["limit"]
    primes = values["primes"]
    assert isinstance(limit, int) and isinstance(primes, list)
    return _inclusion_exclusion_count(limit, primes)


@register_verifier
class CombinatorialCountingVerifier(SpecVerifierBase):
    verifier_id = "msc05_combinatorial_counting_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        mode, values = self._parse_spec(spec)
        candidate = parse_exact_int(candidate_answer)
        expected = _expected_count(mode, values)
        if candidate != expected:
            raise CandidateParseError("incorrect combinatorial count")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("combinatorial_formula_verified",),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[str, dict[str, object]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "combinatorial_counting":
            raise CandidateParseError("unexpected task_type for counting verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "multinomial":
            total = inputs.get("total")
            parts = inputs.get("parts")
            if (
                isinstance(total, bool)
                or not isinstance(total, int)
                or not 1 <= total <= 500
                or not isinstance(parts, list)
                or not 1 <= len(parts) <= 10
                or any(
                    isinstance(part, bool) or not isinstance(part, int) or part < 1
                    for part in parts
                )
                or sum(parts) != total
            ):
                raise CandidateParseError("invalid multinomial inputs")
            return mode, {"total": total, "parts": parts}
        if mode == "derangement":
            count = inputs.get("count")
            forbidden_positions = inputs.get("forbidden_positions")
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or not 1 <= count <= 100
                or not isinstance(forbidden_positions, list)
                or any(
                    isinstance(position, bool)
                    or not isinstance(position, int)
                    or not 0 <= position < count
                    for position in forbidden_positions
                )
                or forbidden_positions != sorted(set(forbidden_positions))
            ):
                raise CandidateParseError("invalid restricted-derangement inputs")
            return mode, {
                "count": count,
                "forbidden_positions": forbidden_positions,
            }
        if mode == "inclusion_exclusion":
            limit = inputs.get("limit")
            primes = inputs.get("primes")
            if (
                isinstance(limit, bool)
                or not isinstance(limit, int)
                or not 1 <= limit <= 10_000
                or not isinstance(primes, list)
                or not 1 <= len(primes) <= 6
                or any(
                    isinstance(prime, bool)
                    or not isinstance(prime, int)
                    or not 2 <= prime <= 10_000
                    or not _is_prime(prime)
                    for prime in primes
                )
                or primes != sorted(set(primes))
            ):
                raise CandidateParseError("invalid inclusion-exclusion inputs")
            return mode, {"limit": limit, "primes": primes}
        raise CandidateParseError("unsupported counting mode")
