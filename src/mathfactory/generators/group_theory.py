from __future__ import annotations

import random
from math import lcm
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


@register_generator
class PermutationOrderGenerator:
    generator_id = "msc20_permutation_order_v1"
    verifier_id = "msc20_permutation_order_verifier_v1"
    msc_codes = ("20B30",)
    msc_primary = "20"
    branch_name = "permutation_groups"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc20_permutation_order_family"
    seed_scope = "msc20_permutation_order_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = min(3 + difficulty // 3, 7)
        permutation = list(range(n))
        rng.shuffle(permutation)
        seen: set[int] = set()
        cycles: list[list[int]] = []
        cycle_lengths = []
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
        order = 1
        for length in cycle_lengths:
            order = lcm(order, length)
        spec = {
            "spec_version": 1,
            "task_type": "permutation_order",
            "inputs": {"permutation": permutation},
            "answer_schema": {"kind": "exact_int", "minimum": 1},
        }
        structure_key = f"permutation_order:n={n}:permutation={tuple(permutation)}"
        steps = (
            step_text("cycles", cycles=cycles),
            step_text("cycle_lengths", lengths=cycle_lengths),
            step_text("lcm", value=order),
        )
        return spec, str(order), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        permutation = spec["inputs"]["permutation"]
        return (
            f"Let sigma be the permutation on 0..{len(permutation) - 1} given by "
            f"{permutation}. Find the multiplicative order of sigma."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="exact_int",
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
class PermutationOrderWordProblemGenerator(PermutationOrderGenerator):
    generator_id = "msc20_permutation_order_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        permutation = spec["inputs"]["permutation"]
        return (
            "A shuffle reorders cards so that the card in position i moves to "
            f"position {permutation}[i]. How many times must this shuffle be "
            "repeated before every card returns to its starting position?"
        )
