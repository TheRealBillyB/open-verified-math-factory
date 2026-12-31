from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from math import prod
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _squarefree_prime_factors(n: int) -> list[int]:
    factors = []
    divisor = 2
    remaining = n
    while divisor * divisor <= remaining:
        if remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
            if remaining % divisor == 0:
                raise CandidateParseError("modulus must be squarefree")
        divisor += 1
    if remaining > 1:
        factors.append(remaining)
    return factors


def _crt_idempotents(factors: list[int]) -> list[int]:
    modulus = prod(factors)
    values = []
    for choices in product((0, 1), repeat=len(factors)):
        value = 0
        for residue, prime in zip(choices, factors, strict=True):
            if residue == 0:
                continue
            partial = modulus // prime
            value += partial * pow(partial, -1, prime)
        values.append(value % modulus)
    return sorted(values)


@register_verifier
class RingIdempotentsVerifier(SpecVerifierBase):
    verifier_id = "msc16_ring_idempotents_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        modulus = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, list):
            raise CandidateParseError("idempotents must be a JSON list")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < modulus
            for value in candidate
        ):
            raise CandidateParseError("idempotents must be residues")
        if candidate != sorted(set(candidate)):
            raise CandidateParseError("idempotents must be strictly increasing")
        factors = _squarefree_prime_factors(modulus)
        expected = _crt_idempotents(factors)
        if candidate != expected:
            raise CandidateParseError("candidate does not list all idempotents")
        checks = [[value, value * value, value * value % modulus] for value in expected]
        expected_steps = (
            step_text("squarefree_factorization", modulus=modulus, primes=factors),
            step_text(
                "idempotent_multiplication_checks",
                modulus=modulus,
                checks=checks,
            ),
            step_text("idempotents", modulus=modulus, values=expected),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=(
                "squarefree_crt_decomposition",
                "all_idempotents_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> int:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "ring_idempotents":
            raise CandidateParseError("unexpected task_type for ring verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        modulus = inputs.get("modulus")
        if isinstance(modulus, bool) or not isinstance(modulus, int) or not 2 <= modulus <= 50_000:
            raise CandidateParseError("modulus must be an integer from 2 to 50000")
        return modulus
