from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def _quantum_steps(
    hamiltonian: list[list[int]],
    observable: list[list[int]],
    state: list[int],
) -> tuple[str, ...]:
    norm_squared = sum(value * value for value in state)
    h_state = _matvec(hamiltonian, state)
    h2_state = _matvec(hamiltonian, h_state)
    expectation = Fraction(
        sum(state[index] * h_state[index] for index in range(len(state))),
        norm_squared,
    )
    second_moment = Fraction(
        sum(state[index] * h2_state[index] for index in range(len(state))),
        norm_squared,
    )
    variance = second_moment - expectation**2
    commutator = [
        [
            sum(
                hamiltonian[row][k] * observable[k][column]
                - observable[row][k] * hamiltonian[k][column]
                for k in range(len(state))
            )
            for column in range(len(state))
        ]
        for row in range(len(state))
    ]
    return (
        step_text(
            "hamiltonian_action",
            h_state=h_state,
            h2_state=h2_state,
            norm_squared=norm_squared,
        ),
        step_text(
            "moments",
            expectation=fraction_text(expectation),
            second_moment=fraction_text(second_moment),
            variance=fraction_text(variance),
        ),
        step_text("commutator", value=commutator),
    )


def _symmetric_matrix(rng: random.Random, size: int, bound: int) -> list[list[int]]:
    matrix = [[0 for _ in range(size)] for _ in range(size)]
    for row in range(size):
        for column in range(row, size):
            matrix[row][column] = rng.randint(-bound, bound)
            matrix[column][row] = matrix[row][column]
    return matrix


def _matvec(matrix: list[list[int]], vector: list[int]) -> list[int]:
    return [
        sum(matrix[row][column] * vector[column] for column in range(len(vector)))
        for row in range(len(vector))
    ]


@register_generator
class QuantumExpectationGenerator(L2SpecGenerator):
    generator_id = "msc81_quantum_expectation_v1"
    verifier_id = "msc81_quantum_expectation_verifier_v1"
    msc_codes = ("81P15",)
    msc_primary = "81"
    branch_name = "quantum_theory"
    framing_type = "symbolic"
    structure_family = "msc81_quantum_expectation_family"
    seed_scope = "msc81_quantum_expectation_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 3
        bound = 1 + difficulty // 2
        hamiltonian = _symmetric_matrix(rng, size, bound)
        observable = _symmetric_matrix(rng, size, bound)
        state = [rng.randint(-bound, bound) for _ in range(size)]
        if not any(state):
            state[rng.randrange(size)] = 1
        norm_squared = sum(value * value for value in state)
        h_state = _matvec(hamiltonian, state)
        h2_state = _matvec(hamiltonian, h_state)
        expectation = Fraction(
            sum(state[index] * h_state[index] for index in range(size)),
            norm_squared,
        )
        second_moment = Fraction(
            sum(state[index] * h2_state[index] for index in range(size)),
            norm_squared,
        )
        variance = second_moment - expectation**2
        commutator = [
            [
                sum(
                    hamiltonian[row][k] * observable[k][column]
                    - observable[row][k] * hamiltonian[k][column]
                    for k in range(size)
                )
                for column in range(size)
            ]
            for row in range(size)
        ]
        spec = {
            "spec_version": 1,
            "task_type": "quantum_expectation",
            "inputs": {
                "hamiltonian": hamiltonian,
                "observable": observable,
                "state": state,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "norm_squared",
                    "expectation",
                    "variance",
                    "commutator",
                ],
            },
        }
        answer = json.dumps(
            {
                "norm_squared": norm_squared,
                "expectation": fraction_text(expectation),
                "variance": fraction_text(variance),
                "commutator": commutator,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"quantum_expectation:H={tuple(tuple(row) for row in hamiltonian)}"
            f":A={tuple(tuple(row) for row in observable)}:psi={tuple(state)}"
        )
        return spec, answer, _quantum_steps(hamiltonian, observable, state), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A finite-dimensional real quantum system has Hamiltonian "
            f"H = {values['hamiltonian']}, observable A = {values['observable']}, "
            f"and unnormalized state psi = {values['state']}. Using "
            "<psi|H|psi>/<psi|psi> for the expectation, compute the norm "
            "squared, expectation of H, variance of H, and commutator "
            "[H,A] = H*A - A*H. Return a JSON object with keys norm_squared "
            "(integer), expectation (exact rational), variance (exact "
            "rational), and commutator (integer matrix)."
        )


@register_generator
class QuantumExpectationWordProblemGenerator(QuantumExpectationGenerator):
    generator_id = "msc81_quantum_expectation_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A real-state quantum model has Hamiltonian "
            f"H = {values['hamiltonian']}, observable A = {values['observable']}, "
            f"and unnormalized state psi = {values['state']}. Normalize the "
            "state, then find the expectation and variance of H and the "
            "commutator [H,A]. Return JSON with keys norm_squared (integer), "
            "expectation (exact rational), variance (exact rational), and "
            "commutator (integer matrix)."
        )
