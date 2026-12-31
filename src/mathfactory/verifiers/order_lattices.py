from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import gcd
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


@register_verifier
class DivisibilityLatticeVerifier(SpecVerifierBase):
    verifier_id = "msc06_divisibility_lattice_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        n, universe, a, b = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"join", "meet"}:
            raise CandidateParseError("candidate must contain join and meet")
        join = candidate["join"]
        meet = candidate["meet"]
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (join, meet)):
            raise CandidateParseError("join and meet must be integers")

        common_multiples = [value for value in universe if value % a == 0 and value % b == 0]
        common_divisors = [value for value in universe if a % value == 0 and b % value == 0]
        expected_join = min(common_multiples)
        expected_meet = max(common_divisors)
        if join != expected_join or meet != expected_meet:
            raise CandidateParseError("candidate does not give the lattice join and meet")
        if join != a * b // gcd(a, b) or meet != gcd(a, b):
            raise CandidateParseError("candidate does not match exact arithmetic")

        expected_steps = (
            step_text("common_divisors", values=common_divisors),
            step_text("common_multiples", values=common_multiples),
            step_text("join_meet", join=expected_join, meet=expected_meet),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=("lattice_valid", "join_meet_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[int], int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "divisibility_lattice":
            raise CandidateParseError("unexpected task_type for lattice verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        n = inputs.get("n")
        universe = inputs.get("universe")
        a = inputs.get("a")
        b = inputs.get("b")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10_000:
            raise CandidateParseError("n must be an integer from 1 to 10000")
        expected_universe = [value for value in range(1, n + 1) if n % value == 0]
        if not isinstance(universe, list) or universe != expected_universe:
            raise CandidateParseError("universe must be the sorted positive divisors of n")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
            raise CandidateParseError("a and b must be integers")
        if a not in universe or b not in universe:
            raise CandidateParseError("a and b must belong to the divisor lattice")
        return n, universe, a, b
