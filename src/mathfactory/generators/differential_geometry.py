from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _curvature_steps(
    expression: sp.Expr,
    point: tuple[int, int],
) -> tuple[str, ...]:
    x, y = sp.symbols("x y")
    fx = sp.diff(expression, x)
    fy = sp.diff(expression, y)
    fxx = sp.diff(fx, x)
    fxy = sp.diff(fx, y)
    fyy = sp.diff(fy, y)
    substitutions = {x: point[0], y: point[1]}
    fx_value = sp.simplify(fx.subs(substitutions))
    fy_value = sp.simplify(fy.subs(substitutions))
    fxx_value = sp.simplify(fxx.subs(substitutions))
    fxy_value = sp.simplify(fxy.subs(substitutions))
    fyy_value = sp.simplify(fyy.subs(substitutions))
    numerator = sp.simplify(fxx_value * fyy_value - fxy_value**2)
    denominator = sp.simplify(1 + fx_value**2 + fy_value**2)
    value = sp.simplify(numerator / denominator**2)
    return (
        step_text(
            "local_derivatives",
            fx=sp.sstr(fx_value),
            fy=sp.sstr(fy_value),
            fxx=sp.sstr(fxx_value),
            fxy=sp.sstr(fxy_value),
            fyy=sp.sstr(fyy_value),
        ),
        step_text(
            "curvature_formula",
            numerator=sp.sstr(numerator),
            denominator=sp.sstr(denominator),
            value=_fraction_text(value),
        ),
    )


def _fraction_text(value: sp.Expr) -> str:
    rational = sp.Rational(value)
    return str(Fraction(int(rational.p), int(rational.q)))


@register_generator
class GraphGaussianCurvatureGenerator:
    generator_id = "msc53_graph_gaussian_curvature_v1"
    verifier_id = "msc53_graph_gaussian_curvature_verifier_v1"
    msc_codes = ("53A05",)
    msc_primary = "53"
    branch_name = "differential_geometry"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc53_graph_gaussian_curvature_family"
    seed_scope = "msc53_graph_gaussian_curvature_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        max_degree = min(2 + (difficulty - 1) // 3, 5)
        x, y = sp.symbols("x y")
        terms: dict[tuple[int, int], int] = {}
        for powers in ((2, 0), (1, 1), (0, 2)):
            coefficient = rng.choice([value for value in range(-3, 4) if value])
            terms[powers] = coefficient
        for degree in range(3, max_degree + 1):
            choices = [(x_power, degree - x_power) for x_power in range(degree + 1)]
            for powers in rng.sample(choices, k=min(2, len(choices))):
                terms[powers] = rng.choice([value for value in range(-3, 4) if value])
        expression = sum(
            coefficient * x**x_power * y**y_power
            for (x_power, y_power), coefficient in sorted(terms.items())
        )
        point = (rng.randint(-2, 2), rng.randint(-2, 2))
        fx = sp.diff(expression, x)
        fy = sp.diff(expression, y)
        fxx = sp.diff(fx, x)
        fxy = sp.diff(fx, y)
        fyy = sp.diff(fy, y)
        denominator = 1 + fx**2 + fy**2
        curvature = (fxx * fyy - fxy**2) / denominator**2
        value = sp.simplify(curvature.subs({x: point[0], y: point[1]}))
        if value == 0:
            return self._build_spec(rng, difficulty)
        spec = {
            "spec_version": 1,
            "task_type": "graph_gaussian_curvature",
            "inputs": {
                "expression": sp.sstr(expression),
                "point": [point[0], point[1]],
            },
            "answer_schema": {"kind": "exact_rational"},
        }
        structure_key = f"graph_gaussian_curvature:f={sp.sstr(expression)}:point={point}"
        return spec, _fraction_text(value), _curvature_steps(expression, point), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"For the surface z = {values['expression']}, find the Gaussian "
            f"curvature at (x, y) = {tuple(values['point'])}. Return an exact "
            "rational number."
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
class GraphGaussianCurvatureWordProblemGenerator(GraphGaussianCurvatureGenerator):
    generator_id = "msc53_graph_gaussian_curvature_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A landscape is modelled by the graph "
            f"z = {values['expression']}. Determine its Gaussian curvature at "
            f"the point above (x, y) = {tuple(values['point'])} as an exact "
            "rational number."
        )
