from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _newton_steps(
    power: int,
    radicand: int,
    initial: int,
    iterations: int,
) -> tuple[str, ...]:
    value = Fraction(initial)
    rows = []
    for index in range(iterations):
        derivative = power * value ** (power - 1)
        if derivative == 0:
            raise ValueError("Newton derivative is zero")
        next_value = value - (value**power - radicand) / derivative
        rows.append(
            {
                "iteration": index + 1,
                "value": str(value),
                "derivative": str(derivative),
                "next_value": str(next_value),
            }
        )
        value = next_value
    return (
        step_text(
            "newton_recurrence",
            power=power,
            radicand=radicand,
            initial=initial,
            iterations=iterations,
        ),
        step_text("newton_iterates", iterations=rows, result=str(value)),
    )


def _newton_iterate(power: int, radicand: int, initial: int, iterations: int) -> Fraction:
    value = Fraction(initial)
    for _ in range(iterations):
        derivative = power * value ** (power - 1)
        if derivative == 0:
            raise ValueError("Newton derivative is zero")
        value -= (value**power - radicand) / derivative
    return value


@register_generator
class NewtonIterationGenerator:
    generator_id = "msc65_newton_iteration_v1"
    verifier_id = "msc65_newton_iteration_verifier_v1"
    msc_codes = ("65H10",)
    msc_primary = "65"
    branch_name = "numerical_analysis"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc65_newton_iteration_family"
    seed_scope = "msc65_newton_iteration_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        power = 2 + (difficulty - 1) // 4
        iterations = 1 + difficulty // 3
        radicand = rng.randint(2, 20 + 10 * difficulty)
        root_floor = 1
        while (root_floor + 1) ** power <= radicand:
            root_floor += 1
        initial = root_floor + 1
        result = _newton_iterate(power, radicand, initial, iterations)
        spec = {
            "spec_version": 1,
            "task_type": "newton_iteration",
            "inputs": {
                "power": power,
                "radicand": radicand,
                "initial": initial,
                "iterations": iterations,
            },
            "answer_schema": {"kind": "exact_rational"},
        }
        structure_key = (
            f"newton_iteration:power={power}:radicand={radicand}"
            f":initial={initial}:iterations={iterations}"
        )
        return spec, str(result), _newton_steps(power, radicand, initial, iterations), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Apply {values['iterations']} Newton iterations to "
            f"f(x) = x**{values['power']} - {values['radicand']}, starting at "
            f"x_0 = {values['initial']}. Return the final iterate as an exact "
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
class NewtonIterationWordProblemGenerator(NewtonIterationGenerator):
    generator_id = "msc65_newton_iteration_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A numerical solver approximates a root of "
            f"x**{values['power']} - {values['radicand']} = 0 using Newton's "
            f"method from x_0 = {values['initial']}. Perform exactly "
            f"{values['iterations']} iterations and return the final exact "
            "rational iterate."
        )
