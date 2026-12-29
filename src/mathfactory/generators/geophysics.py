from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_TRIPLES = (
    (3, 4, 5),
    (5, 12, 13),
    (8, 15, 17),
    (7, 24, 25),
    (20, 21, 29),
    (9, 40, 41),
    (12, 35, 37),
    (11, 60, 61),
    (28, 45, 53),
    (33, 56, 65),
)


def _random_fraction(rng: random.Random, bound: int) -> Fraction:
    return Fraction(rng.randint(1, bound), rng.randint(1, bound))


@register_generator
class SeismicRayGenerator(L3SpecGenerator):
    generator_id = "msc86_seismic_ray_v1"
    verifier_id = "msc86_seismic_ray_verifier_v1"
    msc_codes = ("86A15", "86A20")
    msc_primary = "86"
    branch_name = "geophysics"
    framing_type = "symbolic"
    structure_family = "msc86_seismic_ray_family"
    seed_scope = "msc86_seismic_ray_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        layer_count = 2 + difficulty // 3
        p = _random_fraction(rng, 3 + difficulty)
        thickness_bound = 3 + 2 * difficulty
        layers = []
        slownesses = []
        horizontal_distance = Fraction(0)
        travel_time = Fraction(0)
        for _ in range(layer_count):
            horizontal, vertical, hypotenuse = rng.choice(_TRIPLES)
            thickness = _random_fraction(rng, thickness_bound)
            velocity = horizontal / (p * hypotenuse)
            slowness = p * vertical / horizontal
            layers.append([fraction_text(thickness), fraction_text(velocity)])
            slownesses.append(slowness)
            horizontal_distance += thickness * horizontal / vertical
            travel_time += thickness / (velocity * velocity * slowness)
        spec = {
            "spec_version": 1,
            "task_type": "seismic_ray",
            "inputs": {
                "ray_parameter": fraction_text(p),
                "layers": layers,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "ray_parameter",
                    "vertical_slownesses",
                    "horizontal_distance",
                    "travel_time",
                ],
            },
        }
        answer = json_answer(
            {
                "ray_parameter": fraction_text(p),
                "vertical_slownesses": [fraction_text(value) for value in slownesses],
                "horizontal_distance": fraction_text(horizontal_distance),
                "travel_time": fraction_text(travel_time),
            }
        )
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
        structure_key = (
            f"seismic_ray:p={fraction_text(p)}:layers={tuple(tuple(layer) for layer in layers)}"
        )
        return spec, answer, tuple(steps), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A dimensionless horizontally layered seismic model has ray "
            f"parameter p = {values['ray_parameter']} (horizontal slowness). "
            "Each layer is [thickness h_i, velocity v_i]: "
            f"{values['layers']}. In layer i the vertical slowness is "
            "q_i = sqrt(1/v_i^2 - p^2), the horizontal offset contribution "
            "is h_i*p/q_i, and the travel-time contribution is "
            "h_i/(v_i^2*q_i). Compute every q_i in layer order, the total "
            "horizontal distance sum_i h_i*p/q_i, and the total travel time "
            "sum_i h_i/(v_i^2*q_i). Return a JSON object with keys "
            "ray_parameter, vertical_slownesses (list in layer order), "
            "horizontal_distance, and travel_time, all exact rationals."
        )


@register_generator
class SeismicRayWordProblemGenerator(SeismicRayGenerator):
    generator_id = "msc86_seismic_ray_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A seismic ray crosses horizontal layers with ray parameter "
            f"p = {values['ray_parameter']}. The layers, ordered from top to "
            f"bottom, have [thickness, velocity] = {values['layers']}. For "
            "each layer use q_i = sqrt(1/v_i^2-p^2), horizontal distance "
            "h_i*p/q_i, and travel time h_i*(1/v_i)/q_i. Find all vertical "
            "slownesses, total horizontal distance, and total travel time. "
            "Return JSON with keys ray_parameter, vertical_slownesses, "
            "horizontal_distance, and travel_time, using exact rational "
            "strings."
        )
