from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .wave2_common import L2SpecGenerator


def _classification(value: Fraction) -> str:
    magnitude = abs(value)
    if magnitude < 1:
        return "attracting"
    if magnitude > 1:
        return "repelling"
    return "neutral"


@register_generator
class PolynomialFixedPointsGenerator(L2SpecGenerator):
    generator_id = "msc37_polynomial_fixed_points_v1"
    verifier_id = "msc37_polynomial_fixed_points_verifier_v1"
    msc_codes = ("37C25",)
    msc_primary = "37"
    branch_name = "dynamical_systems"
    framing_type = "symbolic"
    structure_family = "msc37_polynomial_fixed_points_family"
    seed_scope = "msc37_polynomial_fixed_points_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 2 + difficulty
        x = sp.Symbol("x")
        if difficulty <= 3:
            derivative = rng.choice([value for value in range(-3, 4) if value not in (0, 1)])
            fixed = rng.randint(-bound, bound)
            polynomial = derivative * x + fixed * (1 - derivative)
            fixed_points = [fixed]
        elif difficulty <= 7:
            first, second = sorted(rng.sample(range(-bound, bound + 1), k=2))
            scale = rng.choice([value for value in range(-3, 4) if value])
            polynomial = sp.expand(x + scale * (x - first) * (x - second))
            fixed_points = [first, second]
        else:
            roots = sorted(rng.sample(range(-bound, bound + 1), k=3))
            scale = rng.choice([value for value in range(-4, 5) if value])
            polynomial = sp.expand(x + scale * (x - roots[0]) * (x - roots[1]) * (x - roots[2]))
            fixed_points = roots
        coefficients = [
            int(sp.expand(polynomial).coeff(x, power))
            for power in range(sp.Poly(polynomial, x).degree() + 1)
        ]
        derivative_values = [sp.diff(polynomial, x).subs(x, point) for point in fixed_points]
        stability = [_classification(Fraction(int(value), 1)) for value in derivative_values]
        spec = {
            "spec_version": 1,
            "task_type": "polynomial_fixed_points",
            "inputs": {"coefficients": coefficients},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["fixed_points", "stability"],
            },
        }
        answer = json.dumps(
            {
                "fixed_points": [str(point) for point in fixed_points],
                "stability": stability,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"polynomial_dynamics:coefficients={tuple(coefficients)}"
            f":fixed_points={tuple(fixed_points)}"
        )
        return spec, answer, (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        coefficients = spec["inputs"]["coefficients"]
        terms = []
        for power, coefficient in enumerate(coefficients):
            if coefficient:
                terms.append(f"({coefficient})*x**{power}")
        polynomial = " + ".join(terms) if terms else "0"
        return (
            f"For the discrete dynamical system T(x) = {polynomial}, find all "
            "real fixed points in increasing order and classify each using "
            "|T'(x*)| < 1 (attracting), > 1 (repelling), or = 1 (neutral). "
            "Return a JSON object with keys fixed_points (a list of exact "
            "rationals in increasing order) and stability (the matching list "
            "of attracting/repelling/neutral strings)."
        )


@register_generator
class PolynomialFixedPointsWordProblemGenerator(PolynomialFixedPointsGenerator):
    generator_id = "msc37_polynomial_fixed_points_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        coefficients = spec["inputs"]["coefficients"]
        terms = []
        for power, coefficient in enumerate(coefficients):
            if coefficient:
                terms.append(f"({coefficient})*x**{power}")
        polynomial = " + ".join(terms) if terms else "0"
        return (
            "A one-dimensional discrete system updates its state by "
            f"T(x) = {polynomial}. Locate every real equilibrium (fixed point) "
            "in increasing order and classify its stability by comparing "
            "|T'(x*)| with 1. Return JSON with keys fixed_points and stability, "
            "where fixed_points is an increasing list of exact rationals and "
            "stability is the matching list of attracting/repelling/neutral "
            "strings."
        )
