from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


def _linear_code_steps(
    received: list[int],
    syndrome: list[int],
    codeword: list[int],
    message: list[int],
    minimum_distance: int,
    rate: Fraction,
) -> tuple[str, ...]:
    return (
        step_text("parity_syndrome", syndrome=syndrome),
        step_text(
            "corrected_codeword",
            error_positions=[
                index
                for index, (received_bit, codeword_bit) in enumerate(
                    zip(received, codeword, strict=True)
                )
                if received_bit != codeword_bit
            ],
            codeword=codeword,
            message=message,
        ),
        step_text(
            "code_parameters",
            minimum_distance=minimum_distance,
            rate=fraction_text(rate),
        ),
    )


def _rank_gf2(matrix: list[list[int]], columns: int) -> int:
    rows = [row[:] for row in matrix]
    rank = 0
    for column in range(columns):
        pivot = next(
            (index for index in range(rank, len(rows)) if rows[index][column]),
            None,
        )
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for index in range(len(rows)):
            if index != rank and rows[index][column]:
                rows[index] = [
                    left ^ right for left, right in zip(rows[index], rows[rank], strict=True)
                ]
        rank += 1
        if rank == len(rows):
            break
    return rank


def _nullspace_basis(matrix: list[list[int]], columns: int) -> list[int]:
    rows = [row[:] for row in matrix]
    pivot_columns: list[int] = []
    pivot_row = 0
    for column in range(columns):
        pivot = next(
            (index for index in range(pivot_row, len(rows)) if rows[index][column]),
            None,
        )
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        for index in range(len(rows)):
            if index != pivot_row and rows[index][column]:
                rows[index] = [
                    left ^ right for left, right in zip(rows[index], rows[pivot_row], strict=True)
                ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == len(rows):
            break
    free_columns = [column for column in range(columns) if column not in pivot_columns]
    basis = []
    for free in free_columns:
        vector = 1 << free
        for row, pivot_column in enumerate(pivot_columns):
            if rows[row][free]:
                vector |= 1 << pivot_column
        basis.append(vector)
    return basis


def _bit_list(value: int, length: int) -> list[int]:
    return [(value >> position) & 1 for position in range(length)]


def _is_bit(value: object) -> bool:
    return type(value) is int and value in (0, 1)


def _parse_linear_code_inputs(
    inputs: Mapping[str, Any],
) -> tuple[list[list[int]], list[int], int]:
    parity_check = inputs.get("parity_check")
    received = inputs.get("received")
    information_length = inputs.get("information_length")
    if (
        not isinstance(parity_check, list)
        or not 1 <= len(parity_check) <= 8
        or not isinstance(received, list)
        or not 2 <= len(received) <= 18
        or any(not _is_bit(bit) for bit in received)
    ):
        raise CandidateParseError("invalid binary linear-code inputs")
    length = len(received)
    matrix = []
    for row in parity_check:
        if not isinstance(row, list) or len(row) != length or any(not _is_bit(bit) for bit in row):
            raise CandidateParseError("parity_check must be a binary matrix")
        matrix.append(list(row))
    rank = _rank_gf2(matrix, length)
    expected_information_length = length - rank
    if (
        isinstance(information_length, bool)
        or not isinstance(information_length, int)
        or information_length != expected_information_length
        or not 1 <= information_length <= 10
    ):
        raise CandidateParseError("information_length does not match H rank")
    return matrix, list(received), information_length


def _analyze_linear_code(
    parity_check: list[list[int]],
    received: list[int],
    information_length: int,
) -> dict[str, object]:
    length = len(received)
    redundancy = len(parity_check)
    basis = _nullspace_basis(parity_check, length)
    if len(basis) != information_length:
        raise CandidateParseError("H does not have the stated information length")
    codeword_values = []
    for mask in range(1 << len(basis)):
        value = 0
        for index, vector in enumerate(basis):
            if mask & (1 << index):
                value ^= vector
        codeword_values.append(value)
    nonzero_weights = [value.bit_count() for value in codeword_values if value != 0]
    if not nonzero_weights:
        raise CandidateParseError("code must contain a nonzero codeword")
    minimum_distance = min(nonzero_weights)
    received_value = sum(bit << index for index, bit in enumerate(received))
    distances = [(value ^ received_value).bit_count() for value in codeword_values]
    nearest_distance = min(distances)
    nearest = [
        value
        for value, distance in zip(codeword_values, distances, strict=True)
        if distance == nearest_distance
    ]
    if len(nearest) != 1:
        raise CandidateParseError("received word does not have a unique decoding")
    codeword = _bit_list(nearest[0], length)
    syndrome = [
        sum(parity_check[row][column] * received[column] for column in range(length)) % 2
        for row in range(redundancy)
    ]
    return {
        "syndrome": syndrome,
        "codeword": codeword,
        "message": codeword[:information_length],
        "minimum_distance": minimum_distance,
        "rate": Fraction(information_length, length),
    }


def _analyze_linear_code_inputs(inputs: Mapping[str, Any]) -> dict[str, object]:
    parity_check, received, information_length = _parse_linear_code_inputs(inputs)
    return _analyze_linear_code(parity_check, received, information_length)


@register_verifier
class LinearCodeBlockVerifier(SpecVerifierBase):
    verifier_id = "msc94_linear_code_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = self._parse_spec(spec)
        expected = _analyze_linear_code_inputs(inputs)
        candidate = parse_json_answer(candidate_answer)
        required = {
            "syndrome",
            "codeword",
            "message",
            "minimum_distance",
            "rate",
        }
        if not isinstance(candidate, dict) or set(candidate) != required:
            raise CandidateParseError("candidate does not match linear-code schema")
        length = len(expected["codeword"])
        if (
            not isinstance(candidate["syndrome"], list)
            or candidate["syndrome"] != expected["syndrome"]
            or any(not _is_bit(bit) for bit in candidate["syndrome"])
            or not isinstance(candidate["codeword"], list)
            or len(candidate["codeword"]) != length
            or any(not _is_bit(bit) for bit in candidate["codeword"])
            or candidate["codeword"] != expected["codeword"]
            or not isinstance(candidate["message"], list)
            or candidate["message"] != expected["message"]
            or any(not _is_bit(bit) for bit in candidate["message"])
        ):
            raise CandidateParseError("incorrect syndrome or decoded codeword")
        if (
            isinstance(candidate["minimum_distance"], bool)
            or not isinstance(candidate["minimum_distance"], int)
            or candidate["minimum_distance"] != expected["minimum_distance"]
        ):
            raise CandidateParseError("incorrect minimum distance")
        if fraction_value(candidate["rate"], label="rate") != expected["rate"]:
            raise CandidateParseError("incorrect code rate")
        expected_steps = _linear_code_steps(
            list(inputs["received"]),
            expected["syndrome"],
            expected["codeword"],
            expected["message"],
            expected["minimum_distance"],
            expected["rate"],
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "syndrome_verified",
                "unique_decoding_verified",
                "code_parameters_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "linear_code_decode":
            raise CandidateParseError("unexpected task_type for linear-code verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        return inputs
