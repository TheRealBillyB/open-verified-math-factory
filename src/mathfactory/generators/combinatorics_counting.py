from __future__ import annotations

import math
import random
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _restricted_derangement_terms(n: int, forbidden_count: int) -> list[int]:
    return [
        (-1) ** fixed * math.comb(forbidden_count, fixed) * math.factorial(n - fixed)
        for fixed in range(forbidden_count + 1)
    ]


def _restricted_derangement(n: int, forbidden_count: int) -> int:
    return sum(_restricted_derangement_terms(n, forbidden_count))


def _counting_steps(mode: str, values: dict[str, Any], answer: int) -> tuple[str, ...]:
    if mode == "multinomial":
        total = values["total"]
        parts = values["parts"]
        numerator = math.factorial(total)
        denominator = math.prod(math.factorial(part) for part in parts)
        return (
            step_text("multinomial_numerator", total=total, value=numerator),
            step_text("multinomial_denominator", parts=parts, value=denominator),
            step_text("multinomial_count", value=answer),
        )
    if mode == "derangement":
        count = values["count"]
        forbidden_count = len(values["forbidden_positions"])
        terms = _restricted_derangement_terms(count, forbidden_count)
        return (
            step_text(
                "derangement_parameters",
                count=count,
                forbidden_count=forbidden_count,
                total_permutations=math.factorial(count),
            ),
            step_text("inclusion_exclusion_terms", terms=terms),
            step_text("valid_permutation_count", value=answer),
        )
    limit = values["limit"]
    primes = values["primes"]
    union = limit - answer
    return (
        step_text("inclusion_exclusion_parameters", limit=limit, primes=primes),
        step_text("divisible_union", value=union),
        step_text("coprime_count", value=answer),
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


@register_generator
class CombinatorialCountingGenerator(L2SpecGenerator):
    generator_id = "msc05_combinatorial_counting_v1"
    verifier_id = "msc05_combinatorial_counting_verifier_v1"
    msc_codes = ("05A10", "05A05")
    msc_primary = "05"
    branch_name = "combinatorics_counting"
    framing_type = "symbolic"
    structure_family = "msc05_combinatorial_counting_family"
    seed_scope = "msc05_combinatorial_counting_family"
    answer_format = "exact_int"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        if difficulty <= 3:
            mode = "multinomial"
        elif difficulty <= 6:
            mode = "derangement"
        else:
            mode = "inclusion_exclusion"
        if mode == "multinomial":
            parts_count = 2 + difficulty // 2 + rng.randint(0, 1)
            total = parts_count + difficulty + rng.randint(0, 50 + 20 * difficulty)
            cuts = sorted(rng.sample(range(1, total), k=parts_count - 1))
            points = [0, *cuts, total]
            parts = [points[index + 1] - points[index] for index in range(parts_count)]
            answer = math.factorial(total)
            for part in parts:
                answer //= math.factorial(part)
            inputs = {"mode": mode, "total": total, "parts": parts}
            key = f"multinomial:total={total}:parts={tuple(parts)}"
        elif mode == "derangement":
            count = 3 + difficulty + rng.randint(0, 12)
            forbidden_count = rng.randint(0, count)
            forbidden_positions = sorted(rng.sample(range(count), k=forbidden_count))
            answer = _restricted_derangement(count, forbidden_count)
            inputs = {
                "mode": mode,
                "count": count,
                "forbidden_positions": forbidden_positions,
            }
            key = f"derangement:n={count}:forbidden={tuple(forbidden_positions)}"
        else:
            limit = 100 + 25 * difficulty + rng.randint(0, 5000)
            prime_count = min(6, 2 + difficulty // 2)
            primes = sorted(rng.sample(_PRIMES, k=prime_count))
            answer = _inclusion_exclusion_count(limit, primes)
            inputs = {"mode": mode, "limit": limit, "primes": primes}
            key = f"inclusion_exclusion:N={limit}:primes={tuple(primes)}"
        spec = {
            "spec_version": 1,
            "task_type": "combinatorial_counting",
            "inputs": inputs,
            "answer_schema": {"kind": "exact_int", "minimum": 0},
        }
        return spec, str(answer), _counting_steps(mode, inputs, answer), key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "multinomial":
            return (
                f"How many distinct arrangements are there of {values['total']} "
                "labeled positions into the ordered bins of sizes "
                f"{values['parts']}? Compute the multinomial coefficient "
                "n!/(k1!*...*km!) and return an exact integer."
            )
        if values["mode"] == "derangement":
            return (
                f"How many permutations of {values['count']} labeled objects "
                "have no fixed point at any of the 0-based positions "
                f"{values['forbidden_positions']}? Other positions may be "
                "fixed or not. Use inclusion-exclusion and return an exact "
                "integer."
            )
        return (
            f"How many integers from 1 through {values['limit']} are divisible "
            f"by none of the primes {values['primes']}? Use inclusion-exclusion "
            "and return an exact integer count."
        )


@register_generator
class CombinatorialCountingWordProblemGenerator(CombinatorialCountingGenerator):
    generator_id = "msc05_combinatorial_counting_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "multinomial":
            return (
                "A committee must distribute "
                f"{values['total']} distinct tasks among labeled groups with "
                f"sizes {values['parts']}. In how many ways can this be done? "
                "Return an exact integer."
            )
        if values["mode"] == "derangement":
            return (
                f"A mail sorter has {values['count']} distinct letters. How "
                "many arrangements avoid a correctly placed letter at every "
                "0-based position in "
                f"{values['forbidden_positions']}? Other positions are "
                "unrestricted. Return an exact integer."
            )
        return (
            f"Count the integers in [1, {values['limit']}] that have no prime "
            f"factor in {values['primes']}. Return an exact integer count."
        )
