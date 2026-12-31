from __future__ import annotations

import random
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _expectation_steps(outcomes: list[list[int]]) -> tuple[str, ...]:
    total_weight = sum(weight for _, weight in outcomes)
    rows = [
        {"value": value, "weight": weight, "weighted_value": value * weight}
        for value, weight in outcomes
    ]
    numerator = sum(value * weight for value, weight in outcomes)
    return (
        step_text("weighted_moments", outcomes=rows, total_weight=total_weight),
        step_text(
            "expectation",
            numerator=numerator,
            denominator=total_weight,
            value=str(Fraction(numerator, total_weight)),
        ),
    )


def expectation_structure_key(outcomes: list[list[int]]) -> str:
    combined: dict[int, int] = {}
    for value, weight in outcomes:
        combined[value] = combined.get(value, 0) + weight
    divisor = reduce(gcd, combined.values())
    normalized = tuple(sorted((value, weight // divisor) for value, weight in combined.items()))
    return f"probability_expectation:pairs={normalized}"


@register_generator
class ExpectationGenerator:
    generator_id = "msc60_expectation_v1"
    verifier_id = "msc60_expectation_verifier_v1"
    msc_codes = ("60A05",)
    msc_primary = "60"
    branch_name = "probability_expectation"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc60_expectation_family"
    seed_scope = "msc60_expectation_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        count = min(2 + difficulty // 3, 5)
        values = rng.sample(range(-6, 7), k=count)
        weights = [rng.randint(1, 9) for _ in range(count)]
        total = sum(weights)
        expectation = Fraction(
            sum(value * weight for value, weight in zip(values, weights, strict=True)),
            total,
        )
        spec = {
            "spec_version": 1,
            "task_type": "finite_expectation",
            "inputs": {
                "outcomes": [[value, weight] for value, weight in zip(values, weights, strict=True)]
            },
            "answer_schema": {"kind": "exact_rational"},
        }
        structure_key = expectation_structure_key(
            [[value, weight] for value, weight in zip(values, weights, strict=True)]
        )
        return (
            spec,
            str(expectation),
            _expectation_steps(
                [[value, weight] for value, weight in zip(values, weights, strict=True)]
            ),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        outcomes = spec["inputs"]["outcomes"]
        total = sum(weight for _, weight in outcomes)
        distribution = ", ".join(f"P(X={value}) = {weight}/{total}" for value, weight in outcomes)
        return (
            f"A discrete random variable has distribution {distribution}. "
            "Compute E[X] as an exact rational."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="exact_rational",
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
class ExpectationWordProblemGenerator(ExpectationGenerator):
    generator_id = "msc60_expectation_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        outcomes = spec["inputs"]["outcomes"]
        total = sum(weight for _, weight in outcomes)
        prizes = ", ".join(f"{weight} tickets pay {value} points" for value, weight in outcomes)
        return (
            f"A game has {total} equally likely tickets: {prizes}. "
            "What is the expected number of points per ticket?"
        )
