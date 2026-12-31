from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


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


@register_verifier
class CompositeConductionVerifier(SpecVerifierBase):
    verifier_id = "msc80_composite_conduction_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        layers, left, right = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "flux",
            "interface_temperatures",
        }:
            raise CandidateParseError("candidate must contain flux and interface_temperatures")
        flux = fraction_value(candidate["flux"], label="flux")
        raw_interfaces = candidate["interface_temperatures"]
        if not isinstance(raw_interfaces, list) or len(raw_interfaces) != len(layers) - 1:
            raise CandidateParseError("wrong number of interface temperatures")
        interfaces = [
            fraction_value(value, label="interface temperature") for value in raw_interfaces
        ]
        resistance = sum(
            (Fraction(thickness, conductivity) for thickness, conductivity in layers),
            Fraction(0),
        )
        expected_flux = (left - right) / resistance
        if flux != expected_flux:
            raise CandidateParseError("incorrect heat flux")
        expected_interfaces = []
        cumulative = Fraction(0)
        for thickness, conductivity in layers[:-1]:
            cumulative += Fraction(thickness, conductivity)
            expected_interfaces.append(left - expected_flux * cumulative)
        if interfaces != expected_interfaces:
            raise CandidateParseError("incorrect interface temperatures")
        level, step_checks = verify_optional_steps(
            steps,
            _conduction_steps(layers, left, right),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("thermal_resistance_verified", "interface_temperatures_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[list[list[int]], int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "composite_conduction":
            raise CandidateParseError("unexpected task_type for conduction verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        layers = inputs.get("layers")
        left = inputs.get("left_temperature")
        right = inputs.get("right_temperature")
        if not isinstance(layers, list) or not 1 <= len(layers) <= 8:
            raise CandidateParseError("layers must be a list of length 1..8")
        for layer in layers:
            if (
                not isinstance(layer, list)
                or len(layer) != 2
                or any(
                    isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 1000
                    for value in layer
                )
            ):
                raise CandidateParseError("layers must be [thickness, conductivity]")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (left, right)):
            raise CandidateParseError("boundary temperatures must be integers")
        return [list(layer) for layer in layers], left, right
