from __future__ import annotations

import random
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


def _convolution(first: list[int], second: list[int]) -> list[int]:
    size = len(first)
    return [
        sum(first[index] * second[(mode - index) % size] for index in range(size))
        for mode in range(size)
    ]


def _autocorrelation(values: list[int]) -> list[int]:
    size = len(values)
    return [
        sum(values[index] * values[(index + shift) % size] for index in range(size))
        for shift in range(size)
    ]


@register_generator
class CyclicHarmonicGenerator(L3SpecGenerator):
    generator_id = "msc43_cyclic_harmonic_v1"
    verifier_id = "msc43_cyclic_harmonic_verifier_v1"
    msc_codes = ("43A40", "43A70")
    msc_primary = "43"
    branch_name = "abstract_harmonic_analysis"
    framing_type = "symbolic"
    structure_family = "msc43_cyclic_harmonic_family"
    seed_scope = "msc43_cyclic_harmonic_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty
        bound = 5 + 5 * difficulty
        first = [rng.randint(-bound, bound) for _ in range(size)]
        second = [rng.randint(-bound, bound) for _ in range(size)]
        convolution = _convolution(first, second)
        autocorrelation = _autocorrelation(first)
        plancherel = size * sum(value * value for value in first)
        orthogonality = [
            [size if row == column else 0 for column in range(size)] for row in range(size)
        ]
        spec = {
            "spec_version": 1,
            "task_type": "cyclic_harmonic",
            "inputs": {"first": first, "second": second},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "convolution",
                    "autocorrelation",
                    "plancherel_energy",
                    "character_orthogonality",
                ],
            },
        }
        answer = json_answer(
            {
                "convolution": convolution,
                "autocorrelation": autocorrelation,
                "plancherel_energy": plancherel,
                "character_orthogonality": orthogonality,
            }
        )
        steps = (
            step_text("cyclic_convolution", value=convolution),
            step_text("autocorrelation", value=autocorrelation),
            step_text("plancherel_energy", value=plancherel),
            step_text("character_orthogonality", value=orthogonality),
        )
        structure_key = f"cyclic_harmonic:f={tuple(first)}:g={tuple(second)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        size = len(values["first"])
        return (
            f"On the cyclic group Z/{size}Z, indices are taken modulo "
            f"{size}. For f = {values['first']} and g = {values['second']}, "
            "compute the cyclic convolution h_m = sum_j f_j*g_((m-j) mod n), "
            "the autocorrelation a_k = sum_j f_j*f_((j+k) mod n), and the "
            "Plancherel energy sum_m |F_m|^2, where "
            "F_m = sum_j f_j*exp(-2*pi*i*m*j/n), which equals "
            "n*sum_j f_j^2. Also give the character "
            "orthogonality matrix O_(r,s) = sum_j exp(2*pi*i*(r-s)*j/n), "
            "which is n when r=s and 0 otherwise. Return a JSON object with "
            "keys convolution, autocorrelation, plancherel_energy, and "
            "character_orthogonality (an n by n row-major integer matrix)."
        )


@register_generator
class CyclicHarmonicWordProblemGenerator(CyclicHarmonicGenerator):
    generator_id = "msc43_cyclic_harmonic_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        size = len(values["first"])
        return (
            "A finite harmonic-analysis calculation on Z/"
            f"{size}Z uses f = {values['first']} and g = {values['second']}. "
            "Compute the cyclic convolution h_m = sum_j f_j*g_((m-j) mod n), "
            "autocorrelation a_k = sum_j f_j*f_((j+k) mod n), the "
            "Plancherel energy sum_m |F_m|^2 = n*sum_j f_j^2, where "
            "F_m = sum_j f_j*exp(-2*pi*i*m*j/n), and the character "
            "orthogonality matrix "
            "O_(r,s) = sum_j exp(2*pi*i*(r-s)*j/n). Return JSON with keys "
            "convolution, autocorrelation, plancherel_energy, and "
            "character_orthogonality, using the stated index order."
        )
