from __future__ import annotations

import json
import random
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator

_PRIMES = (2, 3, 5, 7, 11, 13)
_DEGREE_BOOST = {2: 4, 3: 2}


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


@register_generator
class PolynomialRingDivisionGenerator(L2SpecGenerator):
    generator_id = "msc16_polynomial_ring_division_v1"
    verifier_id = "msc16_polynomial_ring_division_verifier_v1"
    msc_codes = ("16A05", "16A08")
    msc_primary = "16"
    branch_name = "ring_theory_polynomial_rings"
    framing_type = "symbolic"
    structure_family = "msc16_polynomial_ring_division_family"
    seed_scope = "msc16_polynomial_ring_division_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        prime = _PRIMES[difficulty % len(_PRIMES)]
        degree_boost = _DEGREE_BOOST.get(prime, 0)
        divisor_degree = 2 + difficulty // 2 + degree_boost
        dividend_degree = divisor_degree + 1 + difficulty // 3
        divisor = [rng.randrange(prime) for _ in range(divisor_degree)] + [1]
        dividend = [rng.randrange(prime) for _ in range(dividend_degree)] + [
            rng.randrange(1, prime)
        ]
        quotient, remainder = _divmod_poly(dividend, divisor, prime)
        gcd = _monic_gcd(dividend, divisor, prime)
        spec = {
            "spec_version": 1,
            "task_type": "polynomial_ring_division",
            "inputs": {
                "prime": prime,
                "dividend": dividend,
                "divisor": divisor,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["quotient", "remainder", "gcd"],
                "elements": "integer_mod_p_ascending",
            },
        }
        answer = json.dumps(
            {"quotient": quotient, "remainder": remainder, "gcd": gcd},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"polynomial_ring_division:p={prime}:A={tuple(dividend)}:B={tuple(divisor)}"
        steps = (
            step_text(
                "polynomial_division",
                prime=prime,
                quotient=quotient,
                remainder=remainder,
            ),
            step_text("monic_gcd", prime=prime, gcd=gcd),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"In F_{values['prime']}[x], divide A(x) with ascending coefficient "
            f"list {values['dividend']} by the monic polynomial B(x) with "
            f"ascending coefficient list {values['divisor']}. Also find the "
            "monic gcd(A, B). Return a JSON object with keys quotient, "
            "remainder, and gcd, each an ascending coefficient list reduced "
            "modulo the field characteristic; use [0] for the zero polynomial."
        )


@register_generator
class PolynomialRingDivisionWordProblemGenerator(PolynomialRingDivisionGenerator):
    generator_id = "msc16_polynomial_ring_division_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A finite-field polynomial calculation uses "
            f"F_{values['prime']}[x]. The dividend has ascending coefficients "
            f"{values['dividend']}, and the monic divisor has ascending "
            f"coefficients {values['divisor']}. Find the quotient and "
            "remainder of the division and the monic greatest common divisor. "
            "Return JSON with keys quotient, remainder, and gcd, each an "
            "ascending coefficient list modulo the field characteristic, "
            "using [0] for zero."
        )
