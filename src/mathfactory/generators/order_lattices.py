from __future__ import annotations

import json
import random
from math import gcd
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text

_PRIME_POOL = (2, 3, 5, 7, 11)


def divisors(n: int) -> list[int]:
    return [value for value in range(1, n + 1) if n % value == 0]


def _lattice_modulus(rng: random.Random, difficulty: int) -> int:
    """Build a modulus with more prime factors and larger exponents at depth."""

    prime_count = min(2 + difficulty // 4, len(_PRIME_POOL))
    exponent_cap = 1 + difficulty // 5
    primes = sorted(rng.sample(_PRIME_POOL, k=prime_count))
    n = 1
    for prime in primes:
        max_exponent = exponent_cap
        while max_exponent > 1 and n * prime**max_exponent > 10_000:
            max_exponent -= 1
        if n * prime > 10_000:
            continue
        n *= prime ** rng.randint(1, max_exponent)
    return n


@register_generator
class DivisibilityLatticeGenerator:
    generator_id = "msc06_divisibility_lattice_v1"
    verifier_id = "msc06_divisibility_lattice_verifier_v1"
    msc_codes = ("06A06",)
    msc_primary = "06"
    branch_name = "divisibility_lattice"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc06_divisibility_lattice_family"
    seed_scope = "msc06_divisibility_lattice_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = _lattice_modulus(rng, difficulty)
        universe = divisors(n)
        a, b = rng.sample(universe, k=2)
        join = a * b // gcd(a, b)
        meet = gcd(a, b)
        spec = {
            "spec_version": 1,
            "task_type": "divisibility_lattice",
            "inputs": {"n": n, "universe": universe, "a": a, "b": b},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["join", "meet"],
                "elements": "integer",
            },
        }
        answer = json.dumps(
            {"join": join, "meet": meet},
            sort_keys=True,
            separators=(",", ":"),
        )
        pair = tuple(sorted((a, b)))
        structure_key = f"divisibility_lattice:n={n}:pair={pair}"
        common_divisors = [value for value in universe if a % value == 0 and b % value == 0]
        common_multiples = [value for value in universe if value % a == 0 and value % b == 0]
        steps = (
            step_text("common_divisors", values=common_divisors),
            step_text("common_multiples", values=common_multiples),
            step_text("join_meet", join=join, meet=meet),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        n = spec["inputs"]["n"]
        a = spec["inputs"]["a"]
        b = spec["inputs"]["b"]
        return (
            f"In the divisibility lattice of positive divisors of {n}, "
            f"find the join (least common multiple) and meet (greatest common "
            f"divisor) of {a} and {b}. Return a JSON object with keys join and meet."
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
class DivisibilityLatticeWordProblemGenerator(DivisibilityLatticeGenerator):
    generator_id = "msc06_divisibility_lattice_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        n = spec["inputs"]["n"]
        a = spec["inputs"]["a"]
        b = spec["inputs"]["b"]
        return (
            f"Two maintenance cycles divide {n} days. Their periods are {a} "
            f"and {b} days. In the divisibility lattice, find their join "
            "(first common repetition) and meet (largest shared divisor). "
            "Return a JSON object with keys join and meet."
        )
