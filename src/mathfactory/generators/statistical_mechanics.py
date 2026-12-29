from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


def _random_fraction(rng: random.Random, bound: int) -> Fraction:
    return Fraction(rng.randint(1, bound), rng.randint(1, bound))


@register_generator
class BoltzmannIsingGenerator(L3SpecGenerator):
    generator_id = "msc82_boltzmann_ising_v1"
    verifier_id = "msc82_boltzmann_ising_verifier_v1"
    msc_codes = ("82B03", "82B20")
    msc_primary = "82"
    branch_name = "statistical_mechanics"
    framing_type = "symbolic"
    structure_family = "msc82_boltzmann_ising_family"
    seed_scope = "msc82_boltzmann_ising_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        state_count = 2 + difficulty // 3
        bound = 5 + 5 * difficulty
        energies = [rng.randint(0, bound) for _ in range(state_count)]
        weights = [_random_fraction(rng, bound) for _ in range(state_count)]
        transfer = [[_random_fraction(rng, bound) for _ in range(2)] for _ in range(2)]
        transfer[1][0] = transfer[0][1]
        partition = sum(weights, Fraction(0))
        probabilities = [weight / partition for weight in weights]
        mean_energy = (
            sum(
                (energy * weight for energy, weight in zip(energies, weights, strict=True)),
                Fraction(0),
            )
            / partition
        )
        trace = transfer[0][0] + transfer[1][1]
        determinant = transfer[0][0] * transfer[1][1] - transfer[0][1] * transfer[1][0]
        spec = {
            "spec_version": 1,
            "task_type": "boltzmann_ising",
            "inputs": {
                "energies": energies,
                "weights": [fraction_text(weight) for weight in weights],
                "transfer_matrix": [[fraction_text(value) for value in row] for row in transfer],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "partition",
                    "probabilities",
                    "mean_energy",
                    "transfer_trace",
                    "transfer_determinant",
                    "eigenvalue_sum",
                    "eigenvalue_product",
                ],
            },
        }
        answer = json_answer(
            {
                "partition": fraction_text(partition),
                "probabilities": [fraction_text(value) for value in probabilities],
                "mean_energy": fraction_text(mean_energy),
                "transfer_trace": fraction_text(trace),
                "transfer_determinant": fraction_text(determinant),
                "eigenvalue_sum": fraction_text(trace),
                "eigenvalue_product": fraction_text(determinant),
            }
        )
        steps = (
            step_text("partition_function", value=fraction_text(partition)),
            step_text(
                "state_probabilities",
                value=[fraction_text(value) for value in probabilities],
            ),
            step_text("mean_energy", value=fraction_text(mean_energy)),
            step_text(
                "transfer_eigenvalue_invariants",
                trace=fraction_text(trace),
                determinant=fraction_text(determinant),
            ),
        )
        structure_key = (
            f"boltzmann_ising:energies={tuple(energies)}"
            f":weights={tuple(spec['inputs']['weights'])}"
            f":T={tuple(tuple(row) for row in spec['inputs']['transfer_matrix'])}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A dimensionless finite-state Boltzmann system has states "
            f"0..{len(values['energies']) - 1}, energies {values['energies']}, "
            "and positive rational Boltzmann weights "
            f"{values['weights']}. For Z = sum_i w_i, the probability of state "
            "i is p_i = w_i/Z and the mean energy is sum_i E_i p_i. A "
            "symmetric 2 by 2 Ising transfer matrix has entries "
            f"{values['transfer_matrix']} (row-major). Compute Z, all "
            "probabilities in state order, the mean energy, and the transfer "
            "matrix trace and determinant (the eigenvalue sum and product). "
            "Return a JSON object with keys partition, probabilities, "
            "mean_energy, transfer_trace, transfer_determinant, "
            "eigenvalue_sum, and eigenvalue_product, all exact rationals."
        )


@register_generator
class BoltzmannIsingWordProblemGenerator(BoltzmannIsingGenerator):
    generator_id = "msc82_boltzmann_ising_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A finite statistical-mechanics model has energies "
            f"{values['energies']} and Boltzmann weights {values['weights']} "
            "for states indexed from 0. Its symmetric Ising transfer matrix "
            f"is {values['transfer_matrix']} in row-major order. Using "
            "Z = sum_i w_i, p_i = w_i/Z, and <E> = sum_i E_i p_i, compute "
            "the partition function, probabilities, mean energy, and the "
            "transfer matrix trace and determinant. Return JSON with keys "
            "partition, probabilities, mean_energy, transfer_trace, "
            "transfer_determinant, eigenvalue_sum, and eigenvalue_product, "
            "using exact rational strings."
        )
