from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import lcm
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_int
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


@register_verifier
class PermutationOrderVerifier(SpecVerifierBase):
    verifier_id = "msc20_permutation_order_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        permutation = self._parse_spec(spec)
        n = len(permutation)
        current = list(range(n))
        order = 0
        while True:
            current = [current[permutation[index]] for index in range(n)]
            order += 1
            if current == list(range(n)):
                break
            if order > 10_000:
                raise CandidateParseError("permutation order exceeded the safety bound")
        candidate = parse_exact_int(candidate_answer)
        if candidate != order:
            raise CandidateParseError("candidate does not equal the permutation order")

        seen: set[int] = set()
        cycles: list[list[int]] = []
        cycle_lengths: list[int] = []
        for start in range(n):
            if start in seen:
                continue
            cycle: list[int] = []
            current = start
            while current not in seen:
                seen.add(current)
                cycle.append(current)
                current = permutation[current]
            cycles.append(cycle)
            cycle_lengths.append(len(cycle))
        cycle_order = 1
        for length in cycle_lengths:
            cycle_order = lcm(cycle_order, length)
        if cycle_order != order:
            raise CandidateParseError("cycle decomposition does not match permutation order")
        expected_steps = (
            step_text("cycles", cycles=cycles),
            step_text("cycle_lengths", lengths=cycle_lengths),
            step_text("lcm", value=cycle_order),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=("permutation_valid", "order_verified_by_iteration", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "permutation_order":
            raise CandidateParseError("unexpected task_type for permutation verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        permutation = inputs.get("permutation")
        if not isinstance(permutation, list) or not 1 <= len(permutation) <= 10:
            raise CandidateParseError("permutation must be a list of length 1 to 10")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in permutation):
            raise CandidateParseError("permutation entries must be integers")
        if sorted(permutation) != list(range(len(permutation))):
            raise CandidateParseError("permutation must contain each index exactly once")
        return list(permutation)
