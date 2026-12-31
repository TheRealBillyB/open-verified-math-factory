from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _parse_matrix(raw: object, rows: int, columns: int) -> sp.Matrix:
    if not isinstance(raw, list) or len(raw) != rows:
        raise CandidateParseError("matrix has wrong row count")
    if any(not isinstance(row, list) or len(row) != columns for row in raw):
        raise CandidateParseError("matrix has wrong column count")
    values = []
    for row in raw:
        parsed_row = []
        for value in row:
            if isinstance(value, bool):
                raise CandidateParseError("matrix entries must be rational")
            if isinstance(value, int):
                parsed_row.append(sp.Integer(value))
                continue
            if not isinstance(value, str):
                raise CandidateParseError("matrix entries must be rational")
            try:
                parsed = sp.Rational(value)
            except (ValueError, ZeroDivisionError) as exc:
                raise CandidateParseError("invalid rational matrix entry") from exc
            if abs(parsed) > 1000:
                raise CandidateParseError("matrix entry is too large")
            parsed_row.append(parsed)
        values.append(parsed_row)
    return sp.Matrix(values)


def _matrix_data(matrix: sp.Matrix) -> list[list[int | str]]:
    result: list[list[int | str]] = []
    for row in range(matrix.rows):
        values: list[int | str] = []
        for column in range(matrix.cols):
            value = sp.Rational(matrix[row, column])
            values.append(int(value) if value.q == 1 else f"{value.p}/{value.q}")
        result.append(values)
    return result


def _rank_data(
    dimensions: list[int],
    maps: list[sp.Matrix],
) -> tuple[list[int], list[int], list[int]]:
    ranks = [matrix.rank() for matrix in maps]
    incoming_ranks = [0, *ranks]
    outgoing_ranks = [*ranks, 0]
    return ranks, incoming_ranks, outgoing_ranks


@register_verifier
class ChainComplexHomologyVerifier(SpecVerifierBase):
    verifier_id = "msc18_chain_complex_homology_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        dimensions, maps = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"betti_numbers"}:
            raise CandidateParseError("candidate must contain betti_numbers")
        betti = candidate["betti_numbers"]
        if (
            not isinstance(betti, list)
            or len(betti) != len(dimensions)
            or any(isinstance(value, bool) or not isinstance(value, int) for value in betti)
        ):
            raise CandidateParseError("betti_numbers must contain one integer per degree")
        compositions = []
        for left, right in zip(maps, maps[1:], strict=False):
            product = left * right
            if product != sp.zeros(left.rows, right.cols):
                raise CandidateParseError("consecutive boundary maps do not compose to zero")
            compositions.append(product)
        expected = []
        for degree, dimension in enumerate(dimensions):
            incoming_rank = maps[degree - 1].rank() if degree > 0 else 0
            outgoing_rank = maps[degree].rank() if degree < len(maps) else 0
            expected.append(dimension - incoming_rank - outgoing_rank)
        if betti != expected:
            raise CandidateParseError("candidate has incorrect homology dimensions")
        ranks, incoming_ranks, outgoing_ranks = _rank_data(dimensions, maps)
        expected_steps = (
            step_text(
                "boundary_matrices",
                dimensions=dimensions,
                maps=[_matrix_data(matrix) for matrix in maps],
            ),
            step_text(
                "boundary_compositions",
                products=[_matrix_data(product) for product in compositions],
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
                betti_numbers=expected,
            ),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=(
                "boundary_squares_zero",
                "rank_nullity_homology_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[int], list[sp.Matrix]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "chain_complex_homology":
            raise CandidateParseError("unexpected task_type for chain-complex verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        dimensions = inputs.get("dimensions")
        raw_maps = inputs.get("maps")
        if (
            not isinstance(dimensions, list)
            or not 2 <= len(dimensions) <= 6
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 8
                for value in dimensions
            )
        ):
            raise CandidateParseError("dimensions must be integers from 1 to 8")
        if not isinstance(raw_maps, list) or len(raw_maps) != len(dimensions) - 1:
            raise CandidateParseError("maps must have one entry per positive degree")
        maps = [
            _parse_matrix(raw, dimensions[index], dimensions[index + 1])
            for index, raw in enumerate(raw_maps)
        ]
        return list(dimensions), maps
