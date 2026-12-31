from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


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


def _encode(message: list[int], matrix_a: list[list[int]]) -> list[int]:
    redundancy = len(matrix_a)
    parity = [
        sum(matrix_a[row][column] * message[column] for column in range(len(message))) % 2
        for row in range(redundancy)
    ]
    return [*message, *parity]


def _codewords(matrix_a: list[list[int]], message_length: int) -> list[list[int]]:
    words = []
    for value in range(1 << message_length):
        message = [(value >> column) & 1 for column in range(message_length)]
        words.append(_encode(message, matrix_a))
    return words


@register_generator
class LinearCodeBlockGenerator(L2SpecGenerator):
    generator_id = "msc94_linear_code_v1"
    verifier_id = "msc94_linear_code_verifier_v1"
    msc_codes = ("94B05", "94A15")
    msc_primary = "94"
    branch_name = "coding_information_theory"
    framing_type = "symbolic"
    structure_family = "msc94_linear_code_family"
    seed_scope = "msc94_linear_code_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        redundancy = 2 + difficulty // 2
        message_length = 5 + difficulty // 2
        length = redundancy + message_length
        matrix_a = [[rng.getrandbits(1) for _ in range(message_length)] for _ in range(redundancy)]
        if redundancy >= 4:
            nonunit_patterns = [value for value in range(1, 1 << redundancy) if value & (value - 1)]
            selected_columns = rng.sample(
                nonunit_patterns,
                k=message_length,
            )
            for column, pattern in enumerate(selected_columns):
                for row in range(redundancy):
                    matrix_a[row][column] = (pattern >> row) & 1
        else:
            for column in range(message_length):
                if not any(matrix_a[row][column] for row in range(redundancy)):
                    matrix_a[rng.randrange(redundancy)][column] = 1
        parity_check = [
            [*matrix_a[row], *[int(row == column) for column in range(redundancy)]]
            for row in range(redundancy)
        ]
        words = _codewords(matrix_a, message_length)
        nonzero_weights = [sum(word) for word in words if any(word)]
        minimum_distance = min(nonzero_weights)
        correction_radius = (minimum_distance - 1) // 2
        message_value = rng.randrange(1 << message_length)
        message = [(message_value >> column) & 1 for column in range(message_length)]
        codeword = _encode(message, matrix_a)
        received = list(codeword)
        error_count = rng.randint(0, correction_radius)
        for position in rng.sample(range(length), k=error_count):
            received[position] ^= 1
        syndrome = [
            sum(parity_check[row][column] * received[column] for column in range(length)) % 2
            for row in range(redundancy)
        ]
        spec = {
            "spec_version": 1,
            "task_type": "linear_code_decode",
            "inputs": {
                "parity_check": parity_check,
                "received": received,
                "information_length": message_length,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "syndrome",
                    "codeword",
                    "message",
                    "minimum_distance",
                    "rate",
                ],
            },
        }
        answer = json.dumps(
            {
                "syndrome": syndrome,
                "codeword": codeword,
                "message": message,
                "minimum_distance": minimum_distance,
                "rate": fraction_text(Fraction(message_length, length)),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"linear_code:n={length}:k={message_length}"
            f":H={tuple(tuple(row) for row in parity_check)}"
            f":received={tuple(received)}"
        )
        return (
            spec,
            answer,
            _linear_code_steps(
                received,
                syndrome,
                codeword,
                message,
                minimum_distance,
                Fraction(message_length, length),
            ),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        parity_check = values["parity_check"]
        received = values["received"]
        message_length = values["information_length"]
        length = len(received)
        return (
            "A binary linear block code has parity-check matrix "
            f"H = {parity_check}, with bit positions 0 through {length - 1}. "
            f"The received word is r = {received}. Codewords c satisfy "
            "H*c^T = 0 over F_2, and the first "
            f"{message_length} positions of each codeword are the message. "
            "The received word has a unique nearest codeword in Hamming "
            "distance. Return a JSON object with keys syndrome (H*r^T mod 2, "
            "as a bit list), codeword (the corrected length-"
            f"{length} bit list), message (its first {message_length} bits), "
            "minimum_distance (the minimum Hamming weight of a nonzero "
            f"codeword), and rate (the exact rational {message_length}/{length})."
        )


@register_generator
class LinearCodeBlockWordProblemGenerator(LinearCodeBlockGenerator):
    generator_id = "msc94_linear_code_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        parity_check = values["parity_check"]
        received = values["received"]
        message_length = values["information_length"]
        length = len(received)
        row_text = ", ".join(
            f"r{index}={''.join(str(bit) for bit in row)}" for index, row in enumerate(parity_check)
        )
        received_text = "".join(str(bit) for bit in received)
        return (
            "A binary message was transmitted in a systematic linear code. "
            f"Its parity-check rows are {row_text}, where each bit string "
            f"lists positions 0 through {length - 1} from left to right. The "
            f"channel delivered the received bit string {received_text}. A "
            "vector c is a codeword exactly when H*c^T = 0 over F_2; the "
            f"first {message_length} positions carry the message. Find the "
            "unique nearest codeword, its syndrome, the minimum nonzero "
            "codeword weight, and the exact code rate. Return JSON with keys "
            f"syndrome, codeword (length {length}), message (length "
            f"{message_length}), minimum_distance, and rate (k/n as an exact "
            "rational)."
        )
