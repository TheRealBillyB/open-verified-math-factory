from __future__ import annotations

import json
import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator


def _trim(values: list[int], prime: int) -> list[int]:
    result = [value % prime for value in values]
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _multiply_mod(
    left: list[int],
    right: list[int],
    modulus: list[int],
    prime: int,
) -> list[int]:
    product = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            product[i + j] = (product[i + j] + a * b) % prime
    return _reduce(product, modulus, prime)


def _reduce(values: list[int], modulus: list[int], prime: int) -> list[int]:
    result = _trim(values, prime)
    degree = len(modulus) - 1
    while len(result) > degree:
        coefficient = result[-1]
        shift = len(result) - len(modulus)
        if coefficient:
            for index in range(len(modulus)):
                result[index + shift] = (
                    result[index + shift] - coefficient * modulus[index]
                ) % prime
        result = _trim(result, prime)
    return result


def _power_mod(
    values: list[int],
    exponent: int,
    modulus: list[int],
    prime: int,
) -> list[int]:
    result = [1]
    base = list(values)
    remaining = exponent
    while remaining:
        if remaining & 1:
            result = _multiply_mod(result, base, modulus, prime)
        base = _multiply_mod(base, base, modulus, prime)
        remaining //= 2
    return result


def _is_irreducible(modulus: list[int], prime: int) -> bool:
    degree = len(modulus) - 1
    if degree < 1 or modulus[-1] != 1:
        return False
    if degree == 1:
        return True
    for divisor_degree in range(1, degree // 2 + 1):
        count = prime**divisor_degree
        for encoded in range(count, 2 * count):
            digits = []
            value = encoded - count
            for _ in range(divisor_degree):
                digits.append(value % prime)
                value //= prime
            divisor = _trim(digits + [1], prime)
            quotient, remainder = _divmod_poly(modulus, divisor, prime)
            if remainder == [0] and len(quotient) > 1:
                return False
    return True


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
        coefficient = remainder[-1]
        quotient[shift] = coefficient
        for index in range(len(divisor)):
            remainder[index + shift] = (
                remainder[index + shift] - coefficient * divisor[index]
            ) % prime
        remainder = _trim(remainder, prime)
    return _trim(quotient, prime), remainder


def _polynomial_text(coefficients: list[int], prime: int) -> str:
    terms = []
    for exponent in range(len(coefficients) - 1, -1, -1):
        coefficient = coefficients[exponent] % prime
        if coefficient == 0:
            continue
        if exponent == 0:
            terms.append(str(coefficient))
        elif exponent == 1:
            terms.append("x" if coefficient == 1 else f"{coefficient}*x")
        else:
            terms.append(f"x**{exponent}" if coefficient == 1 else f"{coefficient}*x**{exponent}")
    return " + ".join(terms) if terms else "0"


@register_generator
class FiniteFieldInverseGenerator:
    generator_id = "msc12_finite_field_inverse_v1"
    verifier_id = "msc12_finite_field_inverse_verifier_v1"
    msc_codes = ("12E20",)
    msc_primary = "12"
    branch_name = "field_theory_finite_fields"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc12_finite_field_inverse_family"
    seed_scope = "msc12_finite_field_inverse_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        prime = (2, 3) if difficulty <= 3 else (2, 3, 5) if difficulty <= 7 else (2, 3, 5, 7)
        p = rng.choice(prime)
        degree = 2 if difficulty <= 6 else 3 + int(difficulty >= 9)
        while True:
            modulus = [rng.randrange(p) for _ in range(degree)] + [1]
            if _is_irreducible(modulus, p):
                break
        element = [rng.randrange(p) for _ in range(degree)]
        if not any(element):
            element[rng.randrange(degree)] = rng.randrange(1, p)
        inverse = _power_mod(element, p**degree - 2, modulus, p)
        inverse = (inverse + [0] * degree)[:degree]
        spec = {
            "spec_version": 1,
            "task_type": "finite_field_inverse",
            "inputs": {
                "prime": p,
                "modulus": modulus,
                "element": element,
            },
            "answer_schema": {
                "kind": "json_list",
                "length": degree,
                "elements": f"integer_mod_{p}_ascending_coefficients",
            },
        }
        answer = json.dumps(inverse, separators=(",", ":"))
        structure_key = (
            f"finite_field_inverse:p={p}:modulus={tuple(modulus)}:element={tuple(element)}"
        )
        return spec, answer, (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        p = values["prime"]
        degree = len(values["modulus"]) - 1
        modulus = _polynomial_text(values["modulus"], p)
        element = _polynomial_text(values["element"], p)
        return (
            f"In GF({p}**{degree}) represented as GF({p})[x]/({modulus}), "
            f"find the multiplicative inverse of {element}. Return a JSON list "
            f"of {degree} coefficients in ascending degree order, reduced mod {p}."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class FiniteFieldInverseWordProblemGenerator(FiniteFieldInverseGenerator):
    generator_id = "msc12_finite_field_inverse_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        p = values["prime"]
        degree = len(values["modulus"]) - 1
        modulus = _polynomial_text(values["modulus"], p)
        element = _polynomial_text(values["element"], p)
        return (
            "A finite-field arithmetic unit works in "
            f"GF({p}**{degree}) = GF({p})[x]/({modulus}). It must divide by "
            f"the nonzero element {element}. Return the inverse as a JSON list "
            f"of {degree} ascending-degree coefficients modulo {p}."
        )
