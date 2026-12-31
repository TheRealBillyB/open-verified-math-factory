from __future__ import annotations

import random
from math import factorial
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _polynomial_text(coefficients: list[int], variable: str) -> str:
    terms = []
    for exponent in range(len(coefficients) - 1, -1, -1):
        coefficient = coefficients[exponent]
        if coefficient == 0:
            continue
        magnitude = abs(coefficient)
        sign = "-" if coefficient < 0 else "+"
        if exponent == 0:
            body = str(magnitude)
        elif exponent == 1:
            body = variable if magnitude == 1 else f"{magnitude}*{variable}"
        else:
            power = f"{variable}**{exponent}"
            body = power if magnitude == 1 else f"{magnitude}*{power}"
        if not terms:
            terms.append(body if coefficient > 0 else f"-{body}")
        else:
            terms.append(f" {sign} {body}")
    return "".join(terms) if terms else "0"


def _linear_factor(center: int) -> str:
    if center < 0:
        return f"z + {abs(center)}"
    if center == 0:
        return "z"
    return f"z - {center}"


@register_generator
class ComplexResidueGenerator:
    generator_id = "msc30_complex_residue_v1"
    verifier_id = "msc30_complex_residue_verifier_v1"
    msc_codes = ("30E20",)
    msc_primary = "30"
    branch_name = "complex_variables"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc30_complex_residue_family"
    seed_scope = "msc30_complex_residue_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        center = rng.randint(-4, 4)
        pole_order = 1 + (difficulty - 1) // 2
        degree = 0 if difficulty <= 2 else 1 + (difficulty - 3) // 3
        coefficients = [rng.randint(-4, 4) for _ in range(degree)]
        leading = 0
        while leading == 0:
            leading = rng.randint(-4, 4)
        coefficients.append(leading)
        rate = rng.randint(1, 2 + difficulty // 5)
        z = sp.Symbol("z")
        polynomial = sum(
            coefficient * z**exponent for exponent, coefficient in enumerate(coefficients)
        )
        shifted = sp.expand(polynomial.subs(z, z + center))
        residue: sp.Expr = sp.Integer(0)
        for power in range(min(degree, pole_order - 1) + 1):
            taylor_coefficient = sp.diff(shifted, z, power).subs(z, 0) / factorial(power)
            residue += (
                taylor_coefficient
                * rate ** (pole_order - 1 - power)
                / factorial(pole_order - 1 - power)
            )
        residue = sp.simplify(residue)
        shifted_coefficients = [sp.expand(shifted).coeff(z, power) for power in range(degree + 1)]
        pole_terms = []
        for series_power in range(pole_order):
            coefficient = sum(
                shifted_coefficients[power]
                * rate ** (series_power - power)
                / factorial(series_power - power)
                for power in range(min(degree, series_power) + 1)
            )
            pole_terms.append(
                {
                    "power": series_power - pole_order,
                    "coefficient": sp.sstr(sp.simplify(coefficient)),
                }
            )
        steps = (
            step_text("pole_terms", terms=pole_terms),
            step_text("residue", power=-1, value=sp.sstr(residue)),
        )
        spec = {
            "spec_version": 1,
            "task_type": "complex_residue",
            "inputs": {
                "center": center,
                "pole_order": pole_order,
                "rate": rate,
                "numerator_coefficients": coefficients,
            },
            "answer_schema": {"kind": "exact_constant"},
        }
        structure_key = (
            f"complex_residue:center={center}:order={pole_order}:rate={rate}"
            f":numerator={tuple(coefficients)}"
        )
        return spec, sp.sstr(residue), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        center = values["center"]
        rate = values["rate"]
        polynomial = _polynomial_text(values["numerator_coefficients"], "z")
        factor = _linear_factor(center)
        return (
            f"Let f(z) = ({polynomial})*exp({rate}*({factor}))/"
            f"({factor})**{values['pole_order']}. Find the residue of f "
            f"at z = {center}. Return an exact constant."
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
class ComplexResidueWordProblemGenerator(ComplexResidueGenerator):
    generator_id = "msc30_complex_residue_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        center = values["center"]
        rate = values["rate"]
        polynomial = _polynomial_text(values["numerator_coefficients"], "z")
        factor = _linear_factor(center)
        return (
            "A contour-integral calculation needs the residue of "
            f"f(z) = ({polynomial})*exp({rate}*({factor}))/"
            f"({factor})**{values['pole_order']} at the isolated "
            f"singularity z = {center}. Return the exact residue."
        )
