from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def _conduction_steps(
    layers: list[list[int]],
    left: int,
    right: int,
) -> tuple[str, ...]:
    resistances = [Fraction(thickness, conductivity) for thickness, conductivity in layers]
    total_resistance = sum(resistances, Fraction(0))
    flux = (left - right) / total_resistance
    cumulative = Fraction(0)
    interfaces = []
    for resistance in resistances[:-1]:
        cumulative += resistance
        interfaces.append(left - flux * cumulative)
    return (
        step_text(
            "thermal_resistances",
            layers=[
                {
                    "layer": list(layer),
                    "resistance": fraction_text(resistance),
                }
                for layer, resistance in zip(layers, resistances, strict=True)
            ],
            total=fraction_text(total_resistance),
        ),
        step_text(
            "heat_flux",
            temperature_difference=left - right,
            resistance=fraction_text(total_resistance),
            flux=fraction_text(flux),
        ),
        step_text(
            "interface_temperatures",
            values=[fraction_text(value) for value in interfaces],
        ),
    )


@register_generator
class CompositeConductionGenerator(L2SpecGenerator):
    generator_id = "msc80_composite_conduction_v1"
    verifier_id = "msc80_composite_conduction_verifier_v1"
    msc_codes = ("80A20",)
    msc_primary = "80"
    branch_name = "thermodynamics_heat_transfer"
    framing_type = "symbolic"
    structure_family = "msc80_composite_conduction_family"
    seed_scope = "msc80_composite_conduction_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        layer_count = 1 + difficulty // 2
        bound = 2 + difficulty
        layers = [[rng.randint(1, bound), rng.randint(1, bound)] for _ in range(layer_count)]
        left = rng.randint(-bound, bound)
        right = rng.randint(-bound, bound)
        if left == right:
            right += 1
        resistance = sum(
            (Fraction(thickness, conductivity) for thickness, conductivity in layers),
            Fraction(0),
        )
        flux = (left - right) / resistance
        interfaces = []
        cumulative = Fraction(0)
        for thickness, conductivity in layers[:-1]:
            cumulative += Fraction(thickness, conductivity)
            interfaces.append(left - flux * cumulative)
        spec = {
            "spec_version": 1,
            "task_type": "composite_conduction",
            "inputs": {
                "layers": layers,
                "left_temperature": left,
                "right_temperature": right,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["flux", "interface_temperatures"],
            },
        }
        answer = json.dumps(
            {
                "flux": fraction_text(flux),
                "interface_temperatures": [fraction_text(value) for value in interfaces],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"composite_conduction:layers={tuple(tuple(layer) for layer in layers)}"
            f":temperatures={(left, right)}"
        )
        return spec, answer, _conduction_steps(layers, left, right), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A dimensionless composite slab has layers ordered left to right "
            f"with [thickness, conductivity] pairs {values['layers']}. The left "
            f"and right boundary temperatures are {values['left_temperature']} "
            f"and {values['right_temperature']}. Steady 1D conduction uses "
            "resistance L/k and flux (T_left - T_right) / sum(L/k). Return a "
            "JSON object with keys flux (exact rational) and "
            "interface_temperatures (a list of exact rationals at the "
            "interfaces from left to right)."
        )


@register_generator
class CompositeConductionWordProblemGenerator(CompositeConductionGenerator):
    generator_id = "msc80_composite_conduction_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Heat flows steadily through a dimensionless layered wall. The "
            f"layers from left to right have [thickness, conductivity] = "
            f"{values['layers']}, with boundary temperatures "
            f"{values['left_temperature']} on the left and "
            f"{values['right_temperature']} on the right. Using series thermal "
            "resistance, return JSON with keys flux (exact rational) and "
            "interface_temperatures (exact rationals ordered left to right)."
        )
