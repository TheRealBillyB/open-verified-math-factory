from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value


def _exact_sqrt(value: Fraction) -> Fraction:
    numerator = math.isqrt(value.numerator)
    denominator = math.isqrt(value.denominator)
    if numerator * numerator != value.numerator or denominator * denominator != value.denominator:
        raise CandidateParseError("vertical slowness is not rational")
    return Fraction(numerator, denominator)


@register_verifier
class SeismicRayVerifier(L3SpecVerifierBase):
    verifier_id = "msc86_seismic_ray_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "seismic_ray":
            raise CandidateParseError("unexpected task_type for geophysics verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        p = fraction_value(inputs.get("ray_parameter"), label="ray_parameter")
        layers = inputs.get("layers")
        if p < 0 or not isinstance(layers, list) or not 1 <= len(layers) <= 8:
            raise CandidateParseError("invalid seismic-ray inputs")
        slownesses = []
        horizontal_distance = Fraction(0)
        travel_time = Fraction(0)
        for layer in layers:
            if not isinstance(layer, list) or len(layer) != 2:
                raise CandidateParseError("layers must be [thickness, velocity]")
            thickness = fraction_value(layer[0], label="thickness")
            velocity = fraction_value(layer[1], label="velocity")
            if thickness <= 0 or velocity <= 0:
                raise CandidateParseError("layer parameters must be positive")
            radicand = 1 / (velocity * velocity) - p * p
            if radicand <= 0:
                raise CandidateParseError("ray does not propagate in every layer")
            slowness = _exact_sqrt(radicand)
            slownesses.append(slowness)
            horizontal_distance += thickness * p / slowness
            travel_time += thickness / (velocity * velocity * slowness)
        answer = {
            "ray_parameter": fraction_text(p),
            "vertical_slownesses": [fraction_text(value) for value in slownesses],
            "horizontal_distance": fraction_text(horizontal_distance),
            "travel_time": fraction_text(travel_time),
        }
        steps = [
            step_text(
                "vertical_slowness",
                layer=index,
                value=fraction_text(value),
            )
            for index, value in enumerate(slownesses)
        ]
        steps.extend(
            (
                step_text(
                    "horizontal_distance",
                    value=fraction_text(horizontal_distance),
                ),
                step_text("travel_time", value=fraction_text(travel_time)),
            )
        )
        return answer, tuple(steps)
