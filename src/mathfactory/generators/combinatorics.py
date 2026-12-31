from __future__ import annotations

import random
from math import comb
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


@register_generator
class CombinationsGenerator:
    generator_id = "msc05_combinations_v1"
    verifier_id = "msc05_combinations_verifier_v1"
    msc_codes = ("05A",)
    msc_primary = "05"
    branch_name = "combinatorics"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc05_combinations_family"
    seed_scope = "msc05_combinations_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = max(2, difficulty + 2)
        k = rng.randint(0, n)
        answer = comb(n, k)
        spec = {
            "spec_version": 1,
            "task_type": "combinations_count",
            "inputs": {"n": n, "k": k},
            "answer_schema": {"kind": "exact_int", "minimum": 0},
        }
        steps = (
            step_text(
                "binomial_formula",
                formula="C(n,k)=n!/(k!*(n-k)!)",
                n=n,
                k=k,
            ),
            step_text("binomial_evaluation", n=n, k=k, value=answer),
        )
        return spec, str(answer), steps, f"combinations:n={n}:k={k}"

    def _render(self, spec: dict[str, Any]) -> str:
        n = int(spec["inputs"]["n"])
        k = int(spec["inputs"]["k"])
        return (
            f"How many {k}-element subsets can be chosen from a set with {n} elements? "
            "Return an exact integer."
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
class CombinationsWordProblemGenerator(CombinationsGenerator):
    generator_id = "msc05_combinations_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        n = int(spec["inputs"]["n"])
        k = int(spec["inputs"]["k"])
        return (
            f"A committee of {k} people is chosen from {n} candidates. "
            "How many distinct committees are possible? Return an exact integer."
        )
