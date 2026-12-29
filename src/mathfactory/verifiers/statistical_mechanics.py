from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value


@register_verifier
class BoltzmannIsingVerifier(L3SpecVerifierBase):
    verifier_id = "msc82_boltzmann_ising_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "boltzmann_ising":
            raise CandidateParseError("unexpected task_type for statistical verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        energies = inputs.get("energies")
        raw_weights = inputs.get("weights")
        raw_transfer = inputs.get("transfer_matrix")
        if (
            not isinstance(energies, list)
            or not 1 <= len(energies) <= 8
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in energies
            )
            or not isinstance(raw_weights, list)
            or len(raw_weights) != len(energies)
            or not isinstance(raw_transfer, list)
            or len(raw_transfer) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in raw_transfer)
        ):
            raise CandidateParseError("invalid Boltzmann-system inputs")
        weights = [fraction_value(value, label="weight") for value in raw_weights]
        if any(weight <= 0 for weight in weights):
            raise CandidateParseError("Boltzmann weights must be positive")
        transfer = [
            [fraction_value(value, label="transfer entry") for value in row] for row in raw_transfer
        ]
        if transfer[0][1] != transfer[1][0]:
            raise CandidateParseError("transfer matrix must be symmetric")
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
        answer = {
            "partition": fraction_text(partition),
            "probabilities": [fraction_text(value) for value in probabilities],
            "mean_energy": fraction_text(mean_energy),
            "transfer_trace": fraction_text(trace),
            "transfer_determinant": fraction_text(determinant),
            "eigenvalue_sum": fraction_text(trace),
            "eigenvalue_product": fraction_text(determinant),
        }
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
        return answer, steps
