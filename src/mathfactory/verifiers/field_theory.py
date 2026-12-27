from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase


def _trim(values: list[int], prime: int) -> list[int]:
    result = [value % prime for value in values]
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _divmod(dividend: list[int], divisor: list[int], prime: int) -> tuple[list[int], list[int]]:
    remainder = _trim(dividend, prime)
    quotient = [0] * max(1, len(remainder) - len(divisor) + 1)
    while len(remainder) >= len(divisor) and remainder != [0]:
        shift = len(remainder) - len(divisor)
        coefficient = remainder[-1]
        quotient[shift] = coefficient
        for index, value in enumerate(divisor):
            remainder[index + shift] = (remainder[index + shift] - coefficient * value) % prime
        remainder = _trim(remainder, prime)
    return _trim(quotient, prime), remainder


def _has_nontrivial_factor(modulus: list[int], prime: int) -> bool:
    degree = len(modulus) - 1
    for divisor_degree in range(1, degree // 2 + 1):
        for encoded in range(prime**divisor_degree):
            value = encoded
            coefficients = []
            for _ in range(divisor_degree):
                coefficients.append(value % prime)
                value //= prime
            divisor = coefficients + [1]
            _, remainder = _divmod(modulus, divisor, prime)
            if remainder == [0]:
                return True
    return False


def _multiply_reduce(
    left: list[int],
    right: list[int],
    modulus: list[int],
    prime: int,
) -> list[int]:
    product = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            product[i + j] = (product[i + j] + a * b) % prime
    degree = len(modulus) - 1
    result = _trim(product, prime)
    while len(result) > degree:
        shift = len(result) - len(modulus)
        coefficient = result[-1]
        for index, value in enumerate(modulus):
            result[index + shift] = (result[index + shift] - coefficient * value) % prime
        result = _trim(result, prime)
    return result


@register_verifier
class FiniteFieldInverseVerifier(SpecVerifierBase):
    verifier_id = "msc12_finite_field_inverse_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        prime, modulus, element = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        degree = len(modulus) - 1
        if not isinstance(candidate, list) or len(candidate) != degree:
            raise CandidateParseError("inverse must be a coefficient list of length degree")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < prime
            for value in candidate
        ):
            raise CandidateParseError("inverse coefficients must be residues mod p")
        product = _multiply_reduce(element, candidate, modulus, prime)
        if product != [1]:
            raise CandidateParseError("candidate is not the multiplicative inverse")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("irreducible_modulus", "field_inverse_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[int], list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "finite_field_inverse":
            raise CandidateParseError("unexpected task_type for finite-field verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        prime = inputs.get("prime")
        if prime not in (2, 3, 5, 7) or isinstance(prime, bool):
            raise CandidateParseError("unsupported field characteristic")
        modulus = inputs.get("modulus")
        element = inputs.get("element")
        if (
            not isinstance(modulus, list)
            or not 2 <= len(modulus) <= 6
            or any(isinstance(value, bool) or not isinstance(value, int) for value in modulus)
            or modulus[-1] != 1
            or any(not 0 <= value < prime for value in modulus)
        ):
            raise CandidateParseError("modulus must be a monic polynomial over F_p")
        if _has_nontrivial_factor(modulus, prime):
            raise CandidateParseError("modulus must be irreducible")
        degree = len(modulus) - 1
        if (
            not isinstance(element, list)
            or len(element) != degree
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < prime
                for value in element
            )
            or not any(element)
        ):
            raise CandidateParseError("element must be a nonzero residue polynomial")
        return prime, list(modulus), list(element)
