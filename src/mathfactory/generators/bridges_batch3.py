from __future__ import annotations

import json
import random
from fractions import Fraction
from functools import reduce
from math import factorial, gcd
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else str(value)


def _normalize(values: list[int]) -> tuple[int, ...]:
    divisor = reduce(gcd, (abs(value) for value in values))
    return tuple(value // divisor for value in values) if divisor else tuple(values)


@register_generator
class StepDensityProbabilityGenerator:
    generator_id = "msc28_60_step_density_probability_v1"
    verifier_id = "msc28_60_step_density_probability_verifier_v1"
    msc_codes = ("28A25", "60A05")
    msc_primary = "60"
    branch_name = "measure_probability_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc28_60_step_density_probability_family"
    seed_scope = "msc28_60_step_density_probability_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bin_count = 2 + difficulty // 3
        event_count = 1 + difficulty // 4
        denominator = max(bin_count + 1, 3 + difficulty // 2)
        cuts = sorted(rng.sample(range(1, denominator), k=bin_count - 1))
        numerators = [0, *cuts, denominator]
        breakpoints = [Fraction(numerator, denominator) for numerator in numerators]
        weights = [rng.randint(1, 9) for _ in range(bin_count)]
        event_indices = sorted(rng.sample(range(denominator + 1), k=2 * event_count))
        events = [
            [
                Fraction(event_indices[index], denominator),
                Fraction(event_indices[index + 1], denominator),
            ]
            for index in range(0, len(event_indices), 2)
        ]
        normalizer = sum(
            weight * (breakpoints[index + 1] - breakpoints[index])
            for index, weight in enumerate(weights)
        )
        event_measure = Fraction(0)
        for event_left, event_right in events:
            for index, weight in enumerate(weights):
                overlap = min(event_right, breakpoints[index + 1]) - max(
                    event_left,
                    breakpoints[index],
                )
                if overlap > 0:
                    event_measure += weight * overlap
        probability = event_measure / normalizer
        spec = {
            "spec_version": 1,
            "task_type": "step_density_probability",
            "inputs": {
                "breakpoints": [_fraction_text(value) for value in breakpoints],
                "weights": weights,
                "events": [[_fraction_text(left), _fraction_text(right)] for left, right in events],
            },
            "answer_schema": {"kind": "exact_rational"},
        }
        event_key = tuple((_fraction_text(left), _fraction_text(right)) for left, right in events)
        structure_key = (
            "step_density_probability:"
            f"breakpoints={tuple(_fraction_text(value) for value in breakpoints)}"
            f":weights={_normalize(weights)}"
            f":events={event_key}"
        )
        return spec, str(probability), (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        bins = ", ".join(
            f"weight {weight} on [{values['breakpoints'][index]}, "
            f"{values['breakpoints'][index + 1]}]"
            for index, weight in enumerate(values["weights"])
        )
        events = ", ".join(f"[{left}, {right}]" for left, right in values["events"])
        return (
            "A continuous random variable X on [0, 1] has density proportional "
            f"to the following step function: {bins}. Find P(X in E) for the "
            f"event E = {events}. Return an exact rational probability."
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
class StepDensityProbabilityWordProblemGenerator(StepDensityProbabilityGenerator):
    generator_id = "msc28_60_step_density_probability_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        bins = ", ".join(
            f"relative density {weight} on [{values['breakpoints'][index]}, "
            f"{values['breakpoints'][index + 1]}]"
            for index, weight in enumerate(values["weights"])
        )
        events = ", ".join(f"[{left}, {right}]" for left, right in values["events"])
        return (
            "A sensor measurement X lies in [0, 1]. Its unnormalized density "
            f"has {bins}. For the event E = {events}, find the exact rational "
            "probability P(X in E), normalizing the density over [0, 1]."
        )


@register_generator
class ResidueTrigIntegralGenerator:
    generator_id = "msc30_42_residue_trig_integral_v1"
    verifier_id = "msc30_42_residue_trig_integral_verifier_v1"
    msc_codes = ("30E20", "42A16")
    msc_primary = "30"
    branch_name = "complex_fourier_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc30_42_residue_trig_integral_family"
    seed_scope = "msc30_42_residue_trig_integral_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        offset = rng.randint(2, 5 + difficulty)
        amplitude = rng.randint(1, offset - 1)
        pole_order = 1 + difficulty // 3
        delta = sp.sqrt(offset**2 - amplitude**2)
        inside = (-offset + delta) / amplitude
        outside = (-offset - delta) / amplitude
        z = sp.Symbol("z")
        regular_part = z ** (pole_order - 1) / (amplitude**pole_order * (z - outside) ** pole_order)
        residue = (sp.diff(regular_part, z, pole_order - 1) / factorial(pole_order - 1)).subs(
            z, inside
        )
        answer = sp.simplify(2 * sp.pi * 2**pole_order * residue)
        spec = {
            "spec_version": 1,
            "task_type": "residue_trig_integral",
            "inputs": {
                "offset": offset,
                "amplitude": amplitude,
                "pole_order": pole_order,
                "interval": ["0", "2*pi"],
            },
            "answer_schema": {"kind": "exact_constant"},
        }
        normalized_offset, normalized_amplitude = _normalize([offset, amplitude])
        structure_key = (
            f"residue_trig_integral:a={normalized_offset}:b={normalized_amplitude}:n={pole_order}"
        )
        return spec, sp.sstr(answer), (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Evaluate the exact integral "
            f"integral_0^(2*pi) 1/({values['offset']} + "
            f"{values['amplitude']}*cos(theta))**{values['pole_order']} "
            "d theta. Return an exact constant."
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
class ResidueTrigIntegralWordProblemGenerator(ResidueTrigIntegralGenerator):
    generator_id = "msc30_42_residue_trig_integral_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A periodic signal has a normalization integral over one full "
            "period: integral_0^(2*pi) 1/("
            f"{values['offset']} + {values['amplitude']}*cos(theta))"
            f"**{values['pole_order']} d theta. Evaluate it exactly."
        )


@register_generator
class GaussBonnetBridgeGenerator:
    generator_id = "msc53_55_gauss_bonnet_v1"
    verifier_id = "msc53_55_gauss_bonnet_verifier_v1"
    msc_codes = ("53A05", "55N10")
    msc_primary = "55"
    branch_name = "differential_topology_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc53_55_gauss_bonnet_family"
    seed_scope = "msc53_55_gauss_bonnet_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        # Nonzero-Euler surfaces only: Gauss-Bonnet determines a finite positive
        # area from the mesh and the constant curvature.
        genus = 0 if difficulty <= 2 else 2 + (difficulty - 3) // 2
        vertices = 4 + 6 * genus + rng.randint(0, 6 + 2 * difficulty)
        faces = 2 * vertices - 4 + 4 * genus
        edges = 3 * vertices - 6 + 6 * genus
        euler = 2 - 2 * genus
        curvature: sp.Expr = (
            sp.Integer(rng.randint(1, 3)) if euler > 0 else -sp.Integer(rng.randint(1, 3))
        )
        area = sp.simplify(2 * sp.pi * euler / curvature)
        spec = {
            "spec_version": 1,
            "task_type": "gauss_bonnet_surface",
            "inputs": {
                "vertices": vertices,
                "edges": edges,
                "faces": faces,
                "connected": True,
                "closed": True,
                "orientable": True,
                "gaussian_curvature": sp.sstr(curvature),
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "area",
                    "euler_characteristic",
                    "genus",
                    "betti_numbers",
                ],
            },
        }
        answer = json.dumps(
            {
                "area": sp.sstr(area),
                "euler_characteristic": euler,
                "genus": genus,
                "betti_numbers": [1, 2 * genus, 1],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"gauss_bonnet:V={vertices}:E={edges}:F={faces}:K={sp.sstr(curvature)}"
        return spec, answer, (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A connected closed orientable surface has a triangulation with "
            f"V={values['vertices']}, E={values['edges']}, F={values['faces']}, "
            "and constant Gaussian curvature "
            f"K={values['gaussian_curvature']}. Determine the exact surface area "
            "required by Gauss-Bonnet and the surface topology. Return a JSON "
            "object with keys area (an exact constant), euler_characteristic, "
            "genus, and betti_numbers=[b0, b1, b2] over Q."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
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
class GaussBonnetBridgeWordProblemGenerator(GaussBonnetBridgeGenerator):
    generator_id = "msc53_55_gauss_bonnet_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A closed connected orientable surface has constant Gaussian "
            f"curvature K={values['gaussian_curvature']}. Its triangular mesh "
            f"has V={values['vertices']}, E={values['edges']}, F={values['faces']}. "
            "Determine the exact surface area required by Gauss-Bonnet and the "
            "surface topology. Return JSON with keys area (an exact constant), "
            "euler_characteristic, genus, and betti_numbers=[b0, b1, b2] over Q."
        )
