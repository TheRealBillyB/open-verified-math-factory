from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..dedup import canonical_sympy_structure
from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


@register_generator
class PolynomialDerivativeGenerator:
    generator_id = "msc26_polynomial_derivative_v1"
    verifier_id = "msc26_polynomial_derivative_verifier_v1"
    msc_codes = ("26A",)
    msc_primary = "26"
    branch_name = "real_functions_calculus"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc26_polynomial_derivative_family"
    seed_scope = "msc26_polynomial_derivative_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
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
        spec = {
            "spec_version": 1,
            "task_type": "polynomial_derivative",
            "domain": {
                "variable": "x",
                "coefficients": "integer",
            },
            "inputs": {"expression": expression_text},
            "answer_schema": {"kind": "sympy_expr", "variable": "x"},
        }
        steps = (
            step_text("function", expression=expression_text),
            step_text("differentiate", derivative=derivative_text),
        )
        structure_key = f"polynomial_derivative:{canonical_sympy_structure(expression)}"
        return spec, derivative_text, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        expression = str(spec["inputs"]["expression"])
        return f"Differentiate f(x) = {expression} with respect to x."

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="sympy_expr",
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
class PolynomialDerivativeWordProblemGenerator(PolynomialDerivativeGenerator):
    generator_id = "msc26_polynomial_derivative_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        expression = str(spec["inputs"]["expression"])
        return (
            f"A particle's position is s(x) = {expression}. "
            "Find the instantaneous rate of change s'(x)."
        )
