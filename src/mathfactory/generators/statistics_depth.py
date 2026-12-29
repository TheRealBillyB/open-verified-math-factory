from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


@register_generator
class OLSRegressionGenerator(L3SpecGenerator):
    generator_id = "msc62_ols_regression_v1"
    verifier_id = "msc62_ols_regression_verifier_v1"
    msc_codes = ("62J05",)
    msc_primary = "62"
    branch_name = "statistics_regression"
    framing_type = "symbolic"
    structure_family = "msc62_ols_regression_family"
    seed_scope = "msc62_ols_regression_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        count = 3 + difficulty // 2
        bound = 5 + 5 * difficulty
        while True:
            points = [
                [rng.randint(-bound, bound), rng.randint(-bound, bound)] for _ in range(count)
            ]
            x_mean = Fraction(sum(point[0] for point in points), count)
            sxx = sum((Fraction(point[0]) - x_mean) ** 2 for point in points)
            if sxx:
                break
        y_mean = Fraction(sum(point[1] for point in points), count)
        sxy = sum(
            ((Fraction(point[0]) - x_mean) * (Fraction(point[1]) - y_mean) for point in points),
            Fraction(0),
        )
        slope = sxy / sxx
        intercept = y_mean - slope * x_mean
        residuals = [Fraction(point[1]) - (intercept + slope * point[0]) for point in points]
        sse = sum((residual * residual for residual in residuals), Fraction(0))
        sst = sum((Fraction(point[1]) - y_mean) ** 2 for point in points)
        r_squared = Fraction(1) if sst == 0 else 1 - sse / sst
        spec = {
            "spec_version": 1,
            "task_type": "ols_regression",
            "inputs": {"points": points},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["intercept", "slope", "residuals", "r_squared"],
            },
        }
        answer = json_answer(
            {
                "intercept": fraction_text(intercept),
                "slope": fraction_text(slope),
                "residuals": [fraction_text(value) for value in residuals],
                "r_squared": fraction_text(r_squared),
            }
        )
        steps = (
            step_text(
                "means",
                x_mean=fraction_text(x_mean),
                y_mean=fraction_text(y_mean),
            ),
            step_text(
                "regression_coefficients",
                intercept=fraction_text(intercept),
                slope=fraction_text(slope),
            ),
            step_text(
                "residuals",
                value=[fraction_text(value) for value in residuals],
            ),
            step_text("r_squared", value=fraction_text(r_squared)),
        )
        structure_key = f"ols_regression:points={tuple(tuple(point) for point in points)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        points = spec["inputs"]["points"]
        return (
            "Fit the ordinary least-squares line y = intercept + slope*x to "
            f"the ordered data points {points}. Compute the intercept, slope, "
            "residual for each point in input order, and R^2 = 1-SSE/SST, "
            "using R^2 = 1 when SST = 0. Return a JSON object with keys "
            "intercept, slope, residuals (a list in input order), and "
            "r_squared, all exact rationals."
        )


@register_generator
class OLSRegressionWordProblemGenerator(OLSRegressionGenerator):
    generator_id = "msc62_ols_regression_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        points = spec["inputs"]["points"]
        return (
            "A least-squares regression problem has ordered observations "
            f"{points}. Fit y = intercept + slope*x, compute residuals in "
            "input order, and compute R^2 = 1-SSE/SST (or 1 if SST=0). "
            "Return JSON with keys intercept, slope, residuals, and "
            "r_squared as exact rational strings."
        )
