from __future__ import annotations

import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, polynomial_text


def _flow_steps(
    gradient: int,
    gradient_slope: int,
    viscosity: int,
    height: int,
    top_velocity: int,
) -> tuple[str, ...]:
    y = sp.Symbol("y")
    particular = sp.Rational(gradient, 2 * viscosity) * y * (y - height) + sp.Rational(
        gradient_slope, 6 * viscosity
    ) * y * (y * y - height * height)
    linear_coefficient = sp.Rational(top_velocity, height)
    profile = sp.expand(particular + linear_coefficient * y)
    return (
        step_text(
            "integrate_momentum",
            particular=sp.sstr(particular),
            constant=sp.sstr(sp.Integer(0)),
            linear_coefficient=sp.sstr(linear_coefficient),
        ),
        step_text("boundary_value_profile", expression=sp.sstr(profile)),
    )


@register_generator
class ChannelFlowProfileGenerator(L2SpecGenerator):
    generator_id = "msc76_channel_flow_profile_v1"
    verifier_id = "msc76_channel_flow_profile_verifier_v1"
    msc_codes = ("76D05",)
    msc_primary = "76"
    branch_name = "fluid_mechanics"
    framing_type = "symbolic"
    structure_family = "msc76_channel_flow_profile_family"
    seed_scope = "msc76_channel_flow_profile_family"
    answer_format = "sympy_expr"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 2 + 2 * difficulty
        gradient = rng.choice([value for value in range(-bound, bound + 1) if value])
        viscosity = rng.randint(1, bound)
        height = rng.randint(1, bound)
        top_velocity = 0 if difficulty <= 4 else rng.randint(-bound, bound)
        gradient_slope = (
            0
            if difficulty <= 7
            else rng.choice([value for value in range(-bound, bound + 1) if value])
        )
        y = sp.Symbol("y")
        profile = (
            sp.Rational(gradient, 2 * viscosity) * y * (y - height)
            + sp.Rational(gradient_slope, 6 * viscosity) * y * (y * y - height * height)
            + sp.Rational(top_velocity, height) * y
        )
        spec = {
            "spec_version": 1,
            "task_type": "channel_flow_profile",
            "inputs": {
                "gradient": gradient,
                "gradient_slope": gradient_slope,
                "viscosity": viscosity,
                "height": height,
                "top_velocity": top_velocity,
            },
            "answer_schema": {"kind": "sympy_expr", "variable": "y"},
        }
        structure_key = (
            f"channel_flow:G={gradient}:G1={gradient_slope}"
            f":mu={viscosity}:H={height}:U={top_velocity}"
        )
        return (
            spec,
            sp.sstr(sp.expand(profile)),
            _flow_steps(gradient, gradient_slope, viscosity, height, top_velocity),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        rhs = polynomial_text(
            [values["gradient"], values["gradient_slope"]],
            "y",
        )
        return (
            "A dimensionless laminar channel flow satisfies "
            f"{values['viscosity']}*u''(y) = {rhs} on "
            f"0 < y < {values['height']}, with no slip u(0) = 0 and "
            f"u({values['height']}) = {values['top_velocity']}. "
            "Return the exact velocity profile u(y) as an expression in y."
        )


@register_generator
class ChannelFlowProfileWordProblemGenerator(ChannelFlowProfileGenerator):
    generator_id = "msc76_channel_flow_profile_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        rhs = polynomial_text(
            [values["gradient"], values["gradient_slope"]],
            "y",
        )
        return (
            "A dimensionless viscous fluid flows between plates at y = 0 and "
            f"y = {values['height']}. The steady momentum equation is "
            f"{values['viscosity']}*u''(y) = {rhs}, with "
            f"u(0) = 0 and u({values['height']}) = "
            f"{values['top_velocity']}. Find the exact velocity profile u(y) "
            "as an expression in y."
        )
