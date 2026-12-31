from __future__ import annotations

import json
import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def _normal_mode_steps(
    mass: sp.Matrix,
    stiffness: sp.Matrix,
    frequencies: list[int],
) -> tuple[str, ...]:
    symbol = sp.Symbol("lambda")
    polynomial = sp.Poly((stiffness - symbol * mass).det(), symbol)
    return (
        step_text(
            "generalized_characteristic_polynomial",
            polynomial=sp.sstr(polynomial.as_expr()),
        ),
        step_text(
            "normal_mode_frequencies",
            frequencies=[fraction_text(value) for value in frequencies],
        ),
    )


def _matrix_data(matrix: sp.Matrix) -> list[list[int]]:
    return [
        [int(matrix[row, column]) for column in range(matrix.cols)] for row in range(matrix.rows)
    ]


@register_generator
class NormalModeFrequenciesGenerator(L2SpecGenerator):
    generator_id = "msc70_normal_mode_frequencies_v1"
    verifier_id = "msc70_normal_mode_frequencies_verifier_v1"
    msc_codes = ("70J10",)
    msc_primary = "70"
    branch_name = "mechanics_particles_systems"
    framing_type = "symbolic"
    structure_family = "msc70_normal_mode_frequencies_family"
    seed_scope = "msc70_normal_mode_frequencies_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 4
        bound = 3 + difficulty
        frequencies = sorted(rng.sample(range(1, bound + 1), k=size))
        transform = sp.eye(size)
        for _ in range(2 + difficulty // 2):
            first, second = rng.sample(range(size), k=2)
            coefficient = rng.choice([-2, -1, 1, 2])
            transform[first, :] = transform[first, :] + coefficient * transform[second, :]
        mass = transform.T * transform
        stiffness = transform.T * sp.diag(*frequencies) * transform
        spec = {
            "spec_version": 1,
            "task_type": "normal_mode_frequencies",
            "inputs": {
                "mass": _matrix_data(mass),
                "stiffness": _matrix_data(stiffness),
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["frequencies_squared"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {"frequencies_squared": [fraction_text(value) for value in frequencies]},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"normal_modes:M={tuple(tuple(row) for row in _matrix_data(mass))}"
            f":K={tuple(tuple(row) for row in _matrix_data(stiffness))}"
        )
        return spec, answer, _normal_mode_steps(mass, stiffness, frequencies), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A coupled mass-spring system has mass matrix "
            f"M = {values['mass']} and stiffness matrix K = {values['stiffness']}. "
            "Normal modes satisfy K v = lambda*M v with lambda = omega**2. "
            "Find every normal-mode frequency squared. Return a JSON object with "
            "key frequencies_squared, a list of exact rationals sorted in "
            "increasing order."
        )


@register_generator
class NormalModeFrequenciesWordProblemGenerator(NormalModeFrequenciesGenerator):
    generator_id = "msc70_normal_mode_frequencies_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A mechanical system of coupled oscillators has kinetic-energy mass "
            f"matrix M = {values['mass']} and potential-energy stiffness matrix "
            f"K = {values['stiffness']}. Its normal modes obey K v = lambda*M v "
            "where lambda is angular frequency squared. Return JSON with key "
            "frequencies_squared, listing all lambda values as exact rationals "
            "in increasing order."
        )
