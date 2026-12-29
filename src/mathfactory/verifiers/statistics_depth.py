from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value


@register_verifier
class OLSRegressionVerifier(L3SpecVerifierBase):
    verifier_id = "msc62_ols_regression_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "ols_regression":
            raise CandidateParseError("unexpected task_type for regression verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_points = inputs.get("points")
        if not isinstance(raw_points, list) or not 2 <= len(raw_points) <= 20:
            raise CandidateParseError("points must be a bounded list")
        points = []
        for point in raw_points:
            if not isinstance(point, list) or len(point) != 2:
                raise CandidateParseError("points must be [x,y] pairs")
            points.append(
                (
                    fraction_value(point[0], label="x"),
                    fraction_value(point[1], label="y"),
                )
            )
        count = len(points)
        x_mean = sum((point[0] for point in points), Fraction(0)) / count
        y_mean = sum((point[1] for point in points), Fraction(0)) / count
        sxx = sum(
            ((point[0] - x_mean) ** 2 for point in points),
            Fraction(0),
        )
        if sxx == 0:
            raise CandidateParseError("regression requires distinct x values")
        sxy = sum(
            ((point[0] - x_mean) * (point[1] - y_mean) for point in points),
            Fraction(0),
        )
        slope = sxy / sxx
        intercept = y_mean - slope * x_mean
        residuals = [point[1] - (intercept + slope * point[0]) for point in points]
        sse = sum((residual * residual for residual in residuals), Fraction(0))
        sst = sum(
            ((point[1] - y_mean) ** 2 for point in points),
            Fraction(0),
        )
        r_squared = Fraction(1) if sst == 0 else 1 - sse / sst
        answer = {
            "intercept": fraction_text(intercept),
            "slope": fraction_text(slope),
            "residuals": [fraction_text(value) for value in residuals],
            "r_squared": fraction_text(r_squared),
        }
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
        return answer, steps
