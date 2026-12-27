from __future__ import annotations

import random
from math import comb

from ..models import RawProblem
from ..registry import register_generator


@register_generator
class CombinationsGenerator:
    generator_id = "msc05_combinations_v1"
    verifier_id = "msc05_combinations_verifier_v1"
    msc_codes = ("05A",)
    msc_primary = "05"
    branch_name = "combinatorics"
    difficulty_range = (1, 10)

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        n = max(2, difficulty + 2)
        k = rng.randint(0, n)
        answer = comb(n, k)
        problem = (
            f"How many {k}-element subsets can be chosen from a set with {n} elements? "
            "Return an exact integer."
        )
        steps = (
            "The number of k-element subsets of an n-element set is C(n, k) = n!/(k!(n-k)!).",
            f"C({n}, {k}) = {n}!/({k}!({n}-{k})!) = {answer}",
        )
        return RawProblem(
            problem=problem,
            final_answer=str(answer),
            answer_format="exact_int",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            solution_steps=steps,
            structure_key=f"combinations:n={n}:k={k}",
        )
