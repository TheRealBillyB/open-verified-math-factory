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


def _multiply_raw(left: list[int], right: list[int], prime: int) -> list[int]:
    product = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            product[i + j] = (product[i + j] + a * b) % prime
    return _trim(product, prime)


def _subtract_multiple(
    left: list[int],
    multiplier: list[int],
    right: list[int],
    prime: int,
) -> list[int]:
    product = _multiply_raw(multiplier, right, prime)
    size = max(len(left), len(product))
    result = [0] * size
    for index in range(size):
        left_value = left[index] if index < len(left) else 0
        product_value = product[index] if index < len(product) else 0
        result[index] = (left_value - product_value) % prime
    return _trim(result, prime)


def _divmod_general(
    dividend: list[int],
    divisor: list[int],
    prime: int,
) -> tuple[list[int], list[int]]:
    remainder = _trim(dividend, prime)
    divisor = _trim(divisor, prime)
    if divisor == [0]:
        raise CandidateParseError("polynomial division by zero")
    inverse_leading = pow(divisor[-1], -1, prime)
    quotient = [0] * max(1, len(remainder) - len(divisor) + 1)
    while len(remainder) >= len(divisor) and remainder != [0]:
        shift = len(remainder) - len(divisor)
        coefficient = remainder[-1] * inverse_leading % prime
        quotient[shift] = coefficient
        for index, value in enumerate(divisor):
            remainder[index + shift] = (remainder[index + shift] - coefficient * value) % prime
        remainder = _trim(remainder, prime)
    return _trim(quotient, prime), remainder


def _reduce_mod(values: list[int], modulus: list[int], prime: int) -> list[int]:
    result = _trim(values, prime)
    degree = len(modulus) - 1
    while len(result) > degree:
        shift = len(result) - len(modulus)
        coefficient = result[-1]
        for index, value in enumerate(modulus):
            result[index + shift] = (result[index + shift] - coefficient * value) % prime
        result = _trim(result, prime)
    return result


def _inverse_steps(
    prime: int,
    modulus: list[int],
    element: list[int],
) -> tuple[list[int], tuple[str, ...]]:
    old_remainder, remainder = _trim(list(modulus), prime), _trim(list(element), prime)
    old_element_coefficient, element_coefficient = [0], [1]
    old_modulus_coefficient, modulus_coefficient = [1], [0]
    rounds: list[dict[str, object]] = []
    while remainder != [0]:
        quotient, next_remainder = _divmod_general(old_remainder, remainder, prime)
        rounds.append(
            {
                "dividend": old_remainder,
                "divisor": remainder,
                "quotient": quotient,
                "remainder": next_remainder,
            }
        )
        old_remainder, remainder = remainder, next_remainder
        old_element_coefficient, element_coefficient = (
            element_coefficient,
            _subtract_multiple(
                old_element_coefficient,
                quotient,
                element_coefficient,
                prime,
            ),
        )
        old_modulus_coefficient, modulus_coefficient = (
            modulus_coefficient,
            _subtract_multiple(
                old_modulus_coefficient,
                quotient,
                modulus_coefficient,
                prime,
            ),
        )
    if len(old_remainder) != 1:
        raise CandidateParseError("field element and modulus are not coprime")
    scale = pow(old_remainder[0], -1, prime)
    bezout_element = _trim(
        [value * scale % prime for value in old_element_coefficient],
        prime,
    )
    bezout_modulus = _trim(
        [value * scale % prime for value in old_modulus_coefficient],
        prime,
    )
    inverse = _reduce_mod(bezout_element, modulus, prime)
    inverse = (inverse + [0] * len(modulus))[: len(modulus) - 1]
    product = _multiply_reduce(element, inverse, modulus, prime)
    if product != [1]:
        raise CandidateParseError("extended-Euclid inverse failed its product check")
    steps = (
        step_text("extended_euclid", rounds=rounds),
        step_text(
            "bezout_identity",
            gcd=1,
            element_coefficient=bezout_element,
            modulus_coefficient=bezout_modulus,
        ),
        step_text(
            "modulus_reduction",
            coefficient=bezout_element,
            inverse=inverse,
            product=product,
        ),
    )
    return inverse, steps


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
        derived_inverse, expected_steps = _inverse_steps(prime, modulus, element)
        if candidate != derived_inverse:
            raise CandidateParseError("candidate does not match the derived field inverse")
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("irreducible_modulus", "field_inverse_verified", *step_checks),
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
