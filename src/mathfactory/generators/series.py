from __future__ import annotations

import random
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import fraction_text


def _harmonic(n: int) -> Fraction:
    return sum((Fraction(1, value) for value in range(1, n + 1)), Fraction(0))


def _series_term_text(weights: list[int]) -> str:
    n = sp.Symbol("n")
    term = sp.together(sum(weight / (n + shift) for shift, weight in enumerate(weights)))
    numerator, denominator = sp.fraction(term)
    return f"({sp.sstr(sp.expand(numerator))})/({sp.sstr(denominator)})"


def _normalized_weights(weights: list[int]) -> tuple[int, ...]:
    divisor = reduce(gcd, (abs(value) for value in weights))
    if divisor == 0:
        return tuple(weights)
    return tuple(value // divisor for value in weights)


def _series_solution_steps(weights: list[int], total: Fraction) -> tuple[str, ...]:
    terms = [
        {
            "shift": shift,
            "numerator": weight,
            "denominator": "n" if shift == 0 else f"n + {shift}",
        }
        for shift, weight in enumerate(weights)
    ]
    harmonic_numbers = [_harmonic(shift) for shift in range(len(weights))]
    return (
        step_text(
            "partial_fraction_decomposition",
            terms=terms,
            coefficient_sum=sum(weights),
        ),
        step_text(
            "telescoping_harmonic_sum",
            finite_cutoff_identity="sum_j w_j*(H_(N+j) - H_j)",
            harmonic_numbers=[fraction_text(value) for value in harmonic_numbers],
            weighted_terms=[
                fraction_text(-weight * harmonic)
                for weight, harmonic in zip(weights, harmonic_numbers, strict=True)
            ],
            tail_limit=0,
            value=fraction_text(total),
        ),
    )


@register_generator
class RationalSeriesSumGenerator:
    generator_id = "msc40_rational_series_sum_v1"
    verifier_id = "msc40_rational_series_sum_verifier_v1"
    msc_codes = ("40A30",)
    msc_primary = "40"
    branch_name = "sequences_series"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc40_rational_series_sum_family"
    seed_scope = "msc40_rational_series_sum_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        shift_count = 1 + (difficulty - 1) // 2
        bound = 2 + difficulty // 2
        nonzero = [value for value in range(-bound, bound + 1) if value]
        while True:
            weights = [rng.choice(nonzero) for _ in range(shift_count)]
            weights.append(-sum(weights))
            if all(weights):
                break
        total = -sum(weight * _harmonic(shift) for shift, weight in enumerate(weights))
        spec = {
            "spec_version": 1,
            "task_type": "rational_series_sum",
            "inputs": {"weights": weights},
            "answer_schema": {"kind": "exact_rational"},
        }
        structure_key = f"rational_series_sum:weights={_normalized_weights(weights)}"
        return spec, str(total), _series_solution_steps(weights, total), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        weights = spec["inputs"]["weights"]
        return (
            "Evaluate the infinite series sum_(n=1)^oo "
            f"{_series_term_text(weights)}. Return the exact rational value."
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
class RationalSeriesSumWordProblemGenerator(RationalSeriesSumGenerator):
    generator_id = "msc40_rational_series_sum_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        weights = spec["inputs"]["weights"]
        return (
            "An infinite accumulation has term "
            f"a_n = {_series_term_text(weights)} for n >= 1. Find the exact "
            "rational total sum_(n=1)^oo a_n."
        )
