from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


def _matvec(matrix: list[list[int]], vector: list[int]) -> list[int]:
    return [
        sum(matrix[row][column] * vector[column] for column in range(len(vector)))
        for row in range(len(vector))
    ]


@register_verifier
class QuantumExpectationVerifier(SpecVerifierBase):
    verifier_id = "msc81_quantum_expectation_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        hamiltonian, observable, state = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "norm_squared",
            "expectation",
            "variance",
            "commutator",
        }:
            raise CandidateParseError(
                "candidate must contain norm_squared, expectation, variance, commutator"
            )
        norm_squared = candidate["norm_squared"]
        if isinstance(norm_squared, bool) or not isinstance(norm_squared, int):
            raise CandidateParseError("norm_squared must be an integer")
        expectation = fraction_value(candidate["expectation"], label="expectation")
        variance = fraction_value(candidate["variance"], label="variance")
        commutator = candidate["commutator"]
        size = len(state)
        if (
            not isinstance(commutator, list)
            or len(commutator) != size
            or any(not isinstance(row, list) or len(row) != size for row in commutator)
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for row in commutator
                for value in row
            )
        ):
            raise CandidateParseError("commutator must be a square integer matrix")
        expected_norm = sum(value * value for value in state)
        h_state = _matvec(hamiltonian, state)
        h2_state = _matvec(hamiltonian, h_state)
        expected_expectation = Fraction(
            sum(state[index] * h_state[index] for index in range(size)),
            expected_norm,
        )
        second_moment = Fraction(
            sum(state[index] * h2_state[index] for index in range(size)),
            expected_norm,
        )
        expected_variance = second_moment - expected_expectation**2
        expected_commutator = [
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
        if norm_squared != expected_norm:
            raise CandidateParseError("incorrect norm squared")
        if expectation != expected_expectation:
            raise CandidateParseError("incorrect expectation")
        if variance != expected_variance:
            raise CandidateParseError("incorrect variance")
        if commutator != expected_commutator:
            raise CandidateParseError("incorrect commutator")
        expected_steps = (
            step_text(
                "hamiltonian_action",
                h_state=h_state,
                h2_state=h2_state,
                norm_squared=expected_norm,
            ),
            step_text(
                "moments",
                expectation=fraction_text(expected_expectation),
                second_moment=fraction_text(second_moment),
                variance=fraction_text(expected_variance),
            ),
            step_text("commutator", value=expected_commutator),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "expectation_verified",
                "variance_verified",
                "commutator_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[list[list[int]], list[list[int]], list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "quantum_expectation":
            raise CandidateParseError("unexpected task_type for quantum verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        hamiltonian = inputs.get("hamiltonian")
        observable = inputs.get("observable")
        state = inputs.get("state")
        if not isinstance(hamiltonian, list) or not 2 <= len(hamiltonian) <= 6:
            raise CandidateParseError("hamiltonian must be a square matrix")
        size = len(hamiltonian)
        for matrix in (hamiltonian, observable):
            if (
                not isinstance(matrix, list)
                or len(matrix) != size
                or any(not isinstance(row, list) or len(row) != size for row in matrix)
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not -1000 <= value <= 1000
                    for row in matrix
                    for value in row
                )
                or any(
                    matrix[row][column] != matrix[column][row]
                    for row in range(size)
                    for column in range(size)
                )
            ):
                raise CandidateParseError("operators must be symmetric integer matrices")
        if (
            not isinstance(state, list)
            or len(state) != size
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -1000 <= value <= 1000
                for value in state
            )
            or not any(state)
        ):
            raise CandidateParseError("state must be a nonzero integer vector")
        return hamiltonian, observable, state
