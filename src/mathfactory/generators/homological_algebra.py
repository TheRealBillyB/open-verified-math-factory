from __future__ import annotations

import json
import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator


def _matrix_data(matrix: sp.Matrix) -> list[list[int | str]]:
    result: list[list[int | str]] = []
    for row in range(matrix.rows):
        values: list[int | str] = []
        for column in range(matrix.cols):
            value = sp.Rational(matrix[row, column])
            values.append(int(value) if value.q == 1 else f"{value.p}/{value.q}")
        result.append(values)
    return result


def _maps_key(
    matrices: list[list[list[int | str]]],
) -> tuple[tuple[tuple[int | str, ...], ...], ...]:
    return tuple(tuple(tuple(row) for row in matrix) for matrix in matrices)


def _extension_matrix(
    rng: random.Random,
    rows: int,
    previous: sp.Matrix,
    bound: int,
) -> sp.Matrix:
    basis = previous.T.nullspace()
    if not basis:
        return sp.zeros(rows, previous.rows)
    result_rows = []
    for _ in range(rows):
        coefficients = [rng.randint(-bound, bound) for _ in basis]
        row = sum(
            (
                coefficient * vector.T
                for coefficient, vector in zip(coefficients, basis, strict=True)
            ),
            sp.zeros(1, previous.rows),
        )
        result_rows.append(list(row))
    return sp.Matrix(result_rows)


def _betti_numbers(dimensions: list[int], maps: list[sp.Matrix]) -> list[int]:
    betti = []
    for degree, dimension in enumerate(dimensions):
        incoming_rank = maps[degree - 1].rank() if degree > 0 else 0
        outgoing_rank = maps[degree].rank() if degree < len(maps) else 0
        betti.append(dimension - incoming_rank - outgoing_rank)
    return betti


def _rank_data(
    dimensions: list[int],
    maps: list[sp.Matrix],
) -> tuple[list[int], list[int], list[int]]:
    ranks = [matrix.rank() for matrix in maps]
    incoming_ranks = [0, *ranks]
    outgoing_ranks = [*ranks, 0]
    return ranks, incoming_ranks, outgoing_ranks


@register_generator
class ChainComplexHomologyGenerator(L2SpecGenerator):
    generator_id = "msc18_chain_complex_homology_v1"
    verifier_id = "msc18_chain_complex_homology_verifier_v1"
    msc_codes = ("18G35",)
    msc_primary = "18"
    branch_name = "category_homological_algebra"
    framing_type = "symbolic"
    structure_family = "msc18_chain_complex_homology_family"
    seed_scope = "msc18_chain_complex_homology_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        top_degree = 2 if difficulty <= 6 else 3
        bound = 1 + difficulty // 2
        max_dimension = 2 + difficulty // 3
        dimensions = [rng.randint(2, max_dimension) for _ in range(top_degree + 1)]
        maps_reversed: dict[int, sp.Matrix] = {}
        rightmost = sp.Matrix(
            dimensions[top_degree - 1],
            dimensions[top_degree],
            lambda row, column: rng.randint(-bound, bound),
        )
        maps_reversed[top_degree] = rightmost
        for degree in range(top_degree - 1, 0, -1):
            maps_reversed[degree] = _extension_matrix(
                rng,
                dimensions[degree - 1],
                maps_reversed[degree + 1],
                bound,
            )
        maps = [maps_reversed[degree] for degree in range(1, top_degree + 1)]
        betti = _betti_numbers(dimensions, maps)
        maps_data = [_matrix_data(matrix) for matrix in maps]
        ranks, incoming_ranks, outgoing_ranks = _rank_data(dimensions, maps)
        composition_data = [
            _matrix_data(left * right) for left, right in zip(maps, maps[1:], strict=False)
        ]
        spec = {
            "spec_version": 1,
            "task_type": "chain_complex_homology",
            "inputs": {
                "dimensions": dimensions,
                "maps": maps_data,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["betti_numbers"],
                "elements": "integer",
            },
        }
        answer = json.dumps(
            {"betti_numbers": betti},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"chain_complex:dimensions={tuple(dimensions)}:maps={_maps_key(spec['inputs']['maps'])}"
        )
        steps = (
            step_text(
                "boundary_matrices",
                dimensions=dimensions,
                maps=maps_data,
            ),
            step_text(
                "boundary_compositions",
                products=composition_data,
            ),
            step_text(
                "boundary_ranks",
                ranks=ranks,
                kernel_dimensions=[
                    dimensions[index + 1] - rank for index, rank in enumerate(ranks)
                ],
            ),
            step_text(
                "betti_numbers",
                dimensions=dimensions,
                incoming_ranks=incoming_ranks,
                outgoing_ranks=outgoing_ranks,
                betti_numbers=betti,
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Consider the chain complex over Q with dimensions "
            f"{values['dimensions']} for C_0,...,C_n and boundary maps "
            f"d_1,...,d_n = {values['maps']}, where d_i: C_i -> C_(i-1) and "
            "d_i*d_(i+1) = 0. Compute dim H_i = dim(ker d_i / im d_(i+1)) "
            "with d_0 = 0 and d_(n+1) = 0. Return a JSON object with key "
            "betti_numbers, a list [dim H_0, dim H_1, ...] of integers in "
            "ascending homological degree."
        )


@register_generator
class ChainComplexHomologyWordProblemGenerator(ChainComplexHomologyGenerator):
    generator_id = "msc18_chain_complex_homology_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A finite-dimensional chain complex over the rationals has spaces "
            f"with dimensions {values['dimensions']} and boundary matrices "
            f"{values['maps']} in ascending degree order. Consecutive "
            "compositions are zero. Find the rational homology dimensions in "
            "degrees 0 through n. Return JSON with key betti_numbers, a list "
            "[dim H_0, dim H_1, ...] of integers in ascending degree."
        )
