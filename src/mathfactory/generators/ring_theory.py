from __future__ import annotations

import json
import random
from math import prod
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text

_PRIMES = (2, 3, 5, 7, 11, 13, 17)


def _idempotents(n: int) -> list[int]:
    return [value for value in range(n) if value * value % n == value]


def _derivation_steps(
    modulus: int,
    primes: list[int],
    values: list[int],
) -> tuple[str, ...]:
    checks = [[value, value * value, value * value % modulus] for value in values]
    return (
        step_text("squarefree_factorization", modulus=modulus, primes=primes),
        step_text(
            "idempotent_multiplication_checks",
            modulus=modulus,
            checks=checks,
        ),
        step_text("idempotents", modulus=modulus, values=values),
    )


@register_generator
class RingIdempotentsGenerator:
    generator_id = "msc16_ring_idempotents_v1"
    verifier_id = "msc16_ring_idempotents_verifier_v1"
    msc_codes = ("16A10",)
    msc_primary = "16"
    branch_name = "ring_theory_idempotents"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc16_ring_idempotents_family"
    seed_scope = "msc16_ring_idempotents_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        factor_count = min(1 + difficulty // 2, 6)
        while True:
            primes = sorted(rng.sample(_PRIMES, k=factor_count))
            n = prod(primes)
            if n <= 50_000:
                break
        values = _idempotents(n)
        spec = {
            "spec_version": 1,
            "task_type": "ring_idempotents",
            "inputs": {"modulus": n},
            "answer_schema": {
                "kind": "json_list",
                "elements": "integer",
                "order": "strictly_increasing",
            },
        }
        answer = json.dumps(values, separators=(",", ":"))
        structure_key = f"ring_idempotents:n={n}:primes={tuple(primes)}"
        steps = _derivation_steps(n, primes, values)
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        n = spec["inputs"]["modulus"]
        return (
            f"Find all idempotent elements of Z/{n}Z, meaning residues x with "
            "x**2 = x. Return a strictly increasing JSON list of all such residues."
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
class RingIdempotentsWordProblemGenerator(RingIdempotentsGenerator):
    generator_id = "msc16_ring_idempotents_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        n = spec["inputs"]["modulus"]
        return (
            f"A cyclic state space has {n} states labelled 0 through {n - 1}. "
            "A projection state is idempotent when x*x is congruent to x modulo "
            f"{n}. Return every projection state as a strictly increasing JSON list."
        )
