from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator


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
        amplitude = rng.randint(1, 5)
        diffusivity = rng.randint(1, 3)
        mode = 1 + difficulty // 2
        x = sp.Symbol("x")
        t = sp.Symbol("t")
        solution = (
            amplitude * sp.exp(-diffusivity * (mode * sp.pi) ** 2 * t) * sp.sin(mode * sp.pi * x)
        )
        spec = {
            "spec_version": 1,
            "task_type": "heat_equation_mode",
            "domain": {
                "spatial_variable": "x",
                "time_variable": "t",
                "interval": [0, 1],
            },
            "inputs": {
                "amplitude": amplitude,
                "diffusivity": diffusivity,
                "mode": mode,
            },
            "answer_schema": {"kind": "sympy_expr", "variables": ["x", "t"]},
        }
        structure_key = f"heat_mode:A={amplitude}:c={diffusivity}:n={mode}"
        return spec, sp.sstr(solution), (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Solve u_t = {values['diffusivity']}*u_xx on 0 < x < 1 with "
            "u(0,t) = u(1,t) = 0 and "
            f"u(x,0) = {values['amplitude']}*sin({values['mode']}*pi*x)."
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
        return (
            "A thin rod of length 1 has both ends held at zero temperature. "
            f"Its initial profile is u(x,0) = {values['amplitude']}*"
            f"sin({values['mode']}*pi*x), and heat diffuses with coefficient "
            f"{values['diffusivity']}. Find u(x,t)."
        )
