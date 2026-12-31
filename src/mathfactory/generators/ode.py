from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _rhs_text(a: int, b: int) -> str:
    if b == 0:
        return f"{a}*y(t)"
    return f"{a}*y(t) + ({b})"


@register_generator
class LinearOdeGenerator:
    generator_id = "msc34_linear_ode_v1"
    verifier_id = "msc34_linear_ode_verifier_v1"
    msc_codes = ("34A30",)
    msc_primary = "34"
    branch_name = "ordinary_differential_equations"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc34_linear_ode_family"
    seed_scope = "msc34_linear_ode_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        a = rng.choice([value for value in range(-4, 5) if value != 0])
        b = rng.randint(-5, 5)
        y0 = rng.randint(-5, 5)
        t = sp.Symbol("t")
        solution = (y0 + sp.Rational(b, a)) * sp.exp(a * t) - sp.Rational(b, a)
        integrating_factor = sp.exp(-a * t)
        steps = (
            step_text(
                "integrating_factor",
                linear_coefficient=-a,
                factor=sp.sstr(integrating_factor),
                transformed_rhs=sp.sstr(b * integrating_factor),
            ),
            step_text(
                "characteristic_solution",
                root=a,
                constant=sp.sstr(y0 + sp.Rational(b, a)),
                particular=sp.sstr(-sp.Rational(b, a)),
                solution=sp.sstr(solution),
            ),
        )
        spec = {
            "spec_version": 1,
            "task_type": "first_order_linear_ode",
            "domain": {"independent_variable": "t", "function": "y"},
            "inputs": {"a": a, "b": b, "y0": y0},
            "answer_schema": {"kind": "sympy_expr", "variable": "t"},
        }
        structure_key = f"linear_ode:a={a}:b={b}:y0={y0}"
        return spec, sp.sstr(solution), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        a = spec["inputs"]["a"]
        b = spec["inputs"]["b"]
        y0 = spec["inputs"]["y0"]
        return (
            f"Solve y'(t) = {_rhs_text(a, b)} with y(0) = {y0}. "
            "Return a closed-form expression in t."
        )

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
class LinearOdeWordProblemGenerator(LinearOdeGenerator):
    generator_id = "msc34_linear_ode_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        a = spec["inputs"]["a"]
        b = spec["inputs"]["b"]
        y0 = spec["inputs"]["y0"]
        return (
            "A temperature deviation y(t) from equilibrium satisfies "
            f"y'(t) = {_rhs_text(a, b)}, starting at y(0) = {y0}. "
            "Find y(t)."
        )
