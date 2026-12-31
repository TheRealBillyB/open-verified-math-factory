from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text, polynomial_text


@register_generator
class PlaneCurveTangentGenerator(L2SpecGenerator):
    generator_id = "msc14_plane_curve_tangent_v1"
    verifier_id = "msc14_plane_curve_tangent_verifier_v1"
    msc_codes = ("14H50",)
    msc_primary = "14"
    branch_name = "algebraic_geometry"
    framing_type = "symbolic"
    structure_family = "msc14_plane_curve_tangent_family"
    seed_scope = "msc14_plane_curve_tangent_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 2 + (difficulty - 1) // 3
        bound = 2 + difficulty
        x0 = rng.randint(-bound, bound)
        y0 = rng.choice([value for value in range(-bound, bound + 1) if value])
        a = rng.randint(-bound, bound)
        b = y0 * y0 - x0**degree - a * x0
        slope = Fraction(degree * x0 ** (degree - 1) + a, 2 * y0)
        intercept = y0 - slope * x0
        spec = {
            "spec_version": 1,
            "task_type": "plane_curve_tangent",
            "inputs": {
                "degree": degree,
                "a": a,
                "b": b,
                "point": [x0, y0],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["slope", "intercept"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {"slope": fraction_text(slope), "intercept": fraction_text(intercept)},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"plane_curve_tangent:d={degree}:a={a}:b={b}:point={(x0, y0)}"
        gradient = [-(degree * x0 ** (degree - 1) + a), 2 * y0]
        line_value = slope * x0 + intercept
        steps = (
            step_text(
                "tangent_gradient",
                point=[x0, y0],
                gradient=gradient,
                slope=fraction_text(slope),
            ),
            step_text(
                "tangent_line_evaluation",
                point=[x0, y0],
                line_value=fraction_text(line_value),
                intercept=fraction_text(intercept),
                residual=fraction_text(line_value - y0),
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        coefficients = [0] * (values["degree"] + 1)
        coefficients[0] = values["b"]
        coefficients[1] = values["a"]
        coefficients[values["degree"]] += 1
        curve = polynomial_text(coefficients)
        return (
            f"Consider the plane curve y**2 = {curve}. Find the tangent line at "
            f"P = {tuple(values['point'])}. Return a JSON object with keys "
            "slope and intercept, where the tangent is y = slope*x + intercept; "
            "both values are exact rationals."
        )


@register_generator
class PlaneCurveTangentWordProblemGenerator(PlaneCurveTangentGenerator):
    generator_id = "msc14_plane_curve_tangent_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        coefficients = [0] * (values["degree"] + 1)
        coefficients[0] = values["b"]
        coefficients[1] = values["a"]
        coefficients[values["degree"]] += 1
        curve = polynomial_text(coefficients)
        return (
            "An algebraic curve in the plane is defined implicitly by "
            f"y**2 = {curve}. "
            f"At the point {tuple(values['point'])}, find its tangent line. "
            "Return JSON with keys slope and intercept for y = slope*x + "
            "intercept, with exact rational values."
        )
