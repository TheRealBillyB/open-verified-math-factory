from __future__ import annotations

import random

import sympy as sp

from ..dedup import canonical_sympy_structure
from ..models import RawProblem
from ..registry import register_generator


@register_generator
class PolynomialDerivativeGenerator:
    generator_id = "msc26_polynomial_derivative_v1"
    verifier_id = "msc26_polynomial_derivative_verifier_v1"
    msc_codes = ("26A",)
    msc_primary = "26"
    branch_name = "real_functions_calculus"
    difficulty_range = (1, 10)

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        x = sp.Symbol("x")
        max_degree = 2 + difficulty // 2
        term_count = min(1 + difficulty // 2, 5, max_degree)
        exponents = rng.sample(range(1, max_degree + 1), k=term_count)
        expression = sum(
            rng.choice([value for value in range(-9, 10) if value != 0]) * x**exponent
            for exponent in exponents
        )
        if difficulty >= 4:
            expression += rng.randint(-9, 9)
        derivative = sp.diff(expression, x)
        expression_text = sp.sstr(expression)
        derivative_text = sp.sstr(derivative)
        return RawProblem(
            problem=f"Differentiate f(x) = {expression_text} with respect to x.",
            final_answer=derivative_text,
            answer_format="sympy_expr",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            solution_steps=(
                f"f(x) = {expression_text}",
                f"Differentiate term by term: f'(x) = {derivative_text}",
            ),
            structure_key=f"polynomial_derivative:{canonical_sympy_structure(expression)}",
        )
