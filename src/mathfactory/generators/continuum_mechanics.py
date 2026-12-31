from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def _stress_steps(
    i1: int,
    i2: int,
    i3: int,
    hydrostatic: Fraction,
    von_mises: sp.Expr,
) -> tuple[str, ...]:
    return (
        step_text("principal_invariants", invariants=[str(i1), str(i2), str(i3)]),
        step_text(
            "derived_stress",
            hydrostatic=fraction_text(hydrostatic),
            von_mises=sp.sstr(von_mises),
        ),
    )


def _invariants(tensor: list[list[int]]) -> tuple[int, int, int, Fraction, sp.Expr]:
    if len(tensor) == 2:
        sxx, sxy = tensor[0]
        _, syy = tensor[1]
        i1 = sxx + syy
        i2 = sxx * syy - sxy * sxy
        i3 = 0
        von_mises_squared = sxx * sxx - sxx * syy + syy * syy + 3 * sxy * sxy
    else:
        sxx, sxy, sxz = tensor[0]
        _, syy, syz = tensor[1]
        _, _, szz = tensor[2]
        i1 = sxx + syy + szz
        i2 = sxx * syy + sxx * szz + syy * szz - sxy * sxy - sxz * sxz - syz * syz
        i3 = (
            sxx * syy * szz
            + 2 * sxy * sxz * syz
            - sxx * syz * syz
            - syy * sxz * sxz
            - szz * sxy * sxy
        )
        von_mises_squared = ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) // 2 + 3 * (
            sxy * sxy + sxz * sxz + syz * syz
        )
    hydrostatic = Fraction(i1, 3)
    return i1, i2, i3, hydrostatic, sp.sqrt(von_mises_squared)


@register_generator
class StressInvariantsGenerator(L2SpecGenerator):
    generator_id = "msc74_stress_invariants_v1"
    verifier_id = "msc74_stress_invariants_verifier_v1"
    msc_codes = ("74A10",)
    msc_primary = "74"
    branch_name = "mechanics_deformable_solids"
    framing_type = "symbolic"
    structure_family = "msc74_stress_invariants_family"
    seed_scope = "msc74_stress_invariants_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 if difficulty <= 4 else 3
        bound = 1 + difficulty
        tensor = [[0 for _ in range(size)] for _ in range(size)]
        for row in range(size):
            for column in range(row, size):
                tensor[row][column] = rng.randint(-bound, bound)
                tensor[column][row] = tensor[row][column]
        i1, i2, i3, hydrostatic, von_mises = _invariants(tensor)
        spec = {
            "spec_version": 1,
            "task_type": "stress_invariants",
            "inputs": {"tensor": tensor},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["invariants", "hydrostatic", "von_mises"],
            },
        }
        answer = json.dumps(
            {
                "invariants": [str(i1), str(i2), str(i3)],
                "hydrostatic": fraction_text(hydrostatic),
                "von_mises": sp.sstr(von_mises),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"stress_invariants:tensor={tuple(tuple(row) for row in tensor)}"
        return spec, answer, _stress_steps(i1, i2, i3, hydrostatic, von_mises), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        tensor = spec["inputs"]["tensor"]
        dimension = len(tensor)
        embedding = (
            " Treat the 2D tensor as plane stress in 3D with zero z components."
            if dimension == 2
            else ""
        )
        return (
            f"A dimensionless symmetric Cauchy stress tensor is sigma = {tensor}."
            f"{embedding} Compute its three principal invariants "
            "(I1, I2, I3), the hydrostatic stress (I1/3), and the von Mises "
            "stress sqrt(3/2*s:s), where s = sigma - hydrostatic*I. Return a "
            "JSON object with keys invariants (a list [I1, I2, I3] of exact "
            "constants), hydrostatic (exact rational), and von_mises (an exact "
            "constant)."
        )


@register_generator
class StressInvariantsWordProblemGenerator(StressInvariantsGenerator):
    generator_id = "msc74_stress_invariants_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        tensor = spec["inputs"]["tensor"]
        return (
            "A dimensionless solid has symmetric stress tensor "
            f"sigma = {tensor}. Using the 3D embedding with zero out-of-plane "
            "components when needed, find its principal invariants, "
            "hydrostatic stress, and von Mises stress. Return JSON with keys "
            "invariants=[I1, I2, I3] (exact constants), hydrostatic (exact "
            "rational), and von_mises (exact constant)."
        )
