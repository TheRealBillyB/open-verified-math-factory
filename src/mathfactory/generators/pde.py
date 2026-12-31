from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _heat_solution(terms: list[dict[str, int]], diffusivity: int) -> sp.Expr:
    x = sp.Symbol("x")
    t = sp.Symbol("t")
    return sum(
        int(term["amplitude"])
        * sp.exp(-diffusivity * (int(term["mode"]) * sp.pi) ** 2 * t)
        * sp.sin(int(term["mode"]) * sp.pi * x)
        for term in terms
    )


def _heat_initial(terms: list[dict[str, int]]) -> sp.Expr:
    x = sp.Symbol("x")
    return sum(int(term["amplitude"]) * sp.sin(int(term["mode"]) * sp.pi * x) for term in terms)


def _heat_steps(
    terms: list[dict[str, int]],
    diffusivity: int,
    solution: sp.Expr,
) -> tuple[str, ...]:
    x = sp.Symbol("x")
    t = sp.Symbol("t")
    steps: list[str] = []
    for term in terms:
        mode = int(term["mode"])
        amplitude = int(term["amplitude"])
        eigenvalue = (mode * sp.pi) ** 2
        decay_rate = diffusivity * eigenvalue
        decay = sp.exp(-decay_rate * t)
        eigenfunction = sp.sin(mode * sp.pi * x)
        steps.append(
            step_text(
                "mode_eigenvalue",
                mode=mode,
                eigenvalue=sp.sstr(eigenvalue),
                eigenfunction=sp.sstr(eigenfunction),
            )
        )
        steps.append(
            step_text(
                "mode_decay",
                mode=mode,
                amplitude=amplitude,
                decay_rate=sp.sstr(decay_rate),
                decay=sp.sstr(decay),
                term=sp.sstr(amplitude * decay * eigenfunction),
            )
        )
    steps.append(step_text("superposition", solution=sp.sstr(solution)))
    return tuple(steps)


@register_generator
class HeatEquationGenerator:
    generator_id = "msc35_heat_mode_v1"
    verifier_id = "msc35_heat_mode_verifier_v1"
    msc_codes = ("35K05",)
    msc_primary = "35"
    branch_name = "partial_differential_equations"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc35_heat_mode_family"
    seed_scope = "msc35_heat_mode_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode_count = 1 if difficulty <= 3 else 2 if difficulty <= 7 else 3
        max_mode = max(mode_count, 1 + difficulty // 2)
        modes = sorted(rng.sample(range(1, max_mode + 1), k=mode_count))
        terms = [{"mode": mode, "amplitude": rng.randint(1, 5)} for mode in modes]
        diffusivity = rng.randint(1, 3)
        solution = _heat_solution(terms, diffusivity)
        spec = {
            "spec_version": 1,
            "task_type": "heat_equation_mode",
            "domain": {
                "spatial_variable": "x",
                "time_variable": "t",
                "interval": [0, 1],
            },
            "inputs": {
                "terms": terms,
                "diffusivity": diffusivity,
            },
            "answer_schema": {"kind": "sympy_expr", "variables": ["x", "t"]},
        }
        structure_key = (
            f"heat_mode:terms={tuple((term['mode'], term['amplitude']) for term in terms)}"
            f":c={diffusivity}"
        )
        return (
            spec,
            sp.sstr(solution),
            _heat_steps(terms, diffusivity, solution),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        initial = sp.sstr(_heat_initial(values["terms"]))
        return (
            f"Solve u_t = {values['diffusivity']}*u_xx on 0 < x < 1 with "
            "u(0,t) = u(1,t) = 0 and "
            f"u(x,0) = {initial}. Return an exact expression in x and t."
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
class HeatEquationWordProblemGenerator(HeatEquationGenerator):
    generator_id = "msc35_heat_mode_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        initial = sp.sstr(_heat_initial(values["terms"]))
        return (
            "A thin rod of length 1 has both ends held at zero temperature. "
            f"Its initial profile is u(x,0) = {initial}, and heat diffuses with "
            f"coefficient {values['diffusivity']}. Find an exact expression for "
            "u(x,t) in terms of x and t."
        )
