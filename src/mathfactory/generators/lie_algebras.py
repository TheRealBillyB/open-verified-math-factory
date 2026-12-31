from __future__ import annotations

import json
import random
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator


def _traceless_matrix(rng: random.Random, size: int, bound: int) -> list[list[int]]:
    matrix = [[rng.randint(-bound, bound) for _ in range(size)] for _ in range(size)]
    matrix[-1][-1] = -sum(matrix[index][index] for index in range(size - 1))
    return matrix


def _matrix_product(
    first: list[list[int]],
    second: list[list[int]],
) -> list[list[int]]:
    size = len(first)
    return [
        [
            sum(first[row][inner] * second[inner][column] for inner in range(size))
            for column in range(size)
        ]
        for row in range(size)
    ]


def _structure_constant_records(size: int) -> list[list[int]]:
    """Nonzero matrix-unit structure constants [E_ij, E_kl] = d_jk E_il - d_li E_kj."""

    records = []
    for row in range(size):
        for column in range(size):
            for other_row in range(size):
                for other_column in range(size):
                    if column == other_row:
                        records.append([row, column, other_row, other_column, row, other_column, 1])
                    if other_column == row:
                        records.append(
                            [row, column, other_row, other_column, other_row, column, -1]
                        )
    return records


def _bracket_from_structure_constants(
    first: list[list[int]],
    second: list[list[int]],
    records: list[list[int]],
) -> list[list[int]]:
    size = len(first)
    bracket = [[0 for _ in range(size)] for _ in range(size)]
    for row, column, other_row, other_column, out_row, out_column, coefficient in records:
        bracket[out_row][out_column] += (
            coefficient * first[row][column] * second[other_row][other_column]
        )
    return bracket


@register_generator
class LieBracketGenerator(L2SpecGenerator):
    generator_id = "msc17_lie_bracket_v1"
    verifier_id = "msc17_lie_bracket_verifier_v1"
    msc_codes = ("17B05",)
    msc_primary = "17"
    branch_name = "lie_algebras"
    framing_type = "symbolic"
    structure_family = "msc17_lie_bracket_family"
    seed_scope = "msc17_lie_bracket_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 if difficulty <= 4 else 3 if difficulty <= 7 else 4
        bound = 1 + difficulty
        first = _traceless_matrix(rng, size, bound)
        second = _traceless_matrix(rng, size, bound)
        left_product = _matrix_product(first, second)
        right_product = _matrix_product(second, first)
        structure_constants = _structure_constant_records(size)
        bracket = _bracket_from_structure_constants(
            first,
            second,
            structure_constants,
        )
        trace_form = sum(
            first[row][column] * second[column][row]
            for row in range(size)
            for column in range(size)
        )
        spec = {
            "spec_version": 1,
            "task_type": "lie_bracket_trace_form",
            "inputs": {"A": first, "B": second},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["bracket", "trace_form"],
            },
        }
        answer = json.dumps(
            {"bracket": bracket, "trace_form": trace_form},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"lie_bracket:A={tuple(tuple(row) for row in first)}"
            f":B={tuple(tuple(row) for row in second)}"
        )
        steps = (
            step_text(
                "structure_constants",
                basis="matrix_units",
                size=size,
                constants=structure_constants,
            ),
            step_text(
                "matrix_commutator",
                AB=left_product,
                BA=right_product,
                bracket=bracket,
            ),
            step_text(
                "trace_form",
                diagonal=[left_product[index][index] for index in range(size)],
                value=trace_form,
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "In the matrix Lie algebra of traceless square matrices, compute "
            f"the Lie bracket [A, B] = A*B - B*A for A = {values['A']} and "
            f"B = {values['B']}, and the trace form tr(A*B). Return a JSON "
            "object with keys bracket (a square integer matrix) and trace_form "
            "(an integer)."
        )


@register_generator
class LieBracketWordProblemGenerator(LieBracketGenerator):
    generator_id = "msc17_lie_bracket_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Two traceless matrices A and B belong to a matrix Lie algebra. "
            f"With A = {values['A']} and B = {values['B']}, compute the "
            "commutator [A,B] = A*B - B*A and the bilinear trace form tr(A*B). "
            "Return JSON with keys bracket (the integer matrix) and trace_form "
            "(the integer trace)."
        )
