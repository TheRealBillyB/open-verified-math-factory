from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _simplicial_steps(
    vertices: int,
    edges: list[tuple[int, int]],
    triangles: list[tuple[int, int, int]],
) -> tuple[str, ...]:
    boundary1, boundary2 = _boundary_matrices(vertices, edges, triangles)
    rank1 = sp.Matrix(boundary1).rank() if edges else 0
    rank2 = sp.Matrix(boundary2).rank() if triangles else 0
    euler = vertices - len(edges) + len(triangles)
    betti = [
        vertices - rank1,
        len(edges) - rank1 - rank2,
        len(triangles) - rank2,
    ]
    return (
        step_text(
            "oriented_boundaries",
            boundary_1_columns=[[[start, -1], [end, 1]] for start, end in edges],
            boundary_2_columns=[
                [
                    [[first, second], 1],
                    [[second, third], 1],
                    [[first, third], -1],
                ]
                for first, second, third in triangles
            ],
        ),
        step_text(
            "homology_ranks",
            rank_boundary_1=rank1,
            rank_boundary_2=rank2,
            euler_characteristic=euler,
            betti_numbers=betti,
        ),
    )


def _boundary_matrices(
    vertices: int,
    edges: list[tuple[int, int]],
    triangles: list[tuple[int, int, int]],
) -> tuple[list[list[int]], list[list[int]]]:
    edge_index = {edge: index for index, edge in enumerate(edges)}
    boundary1 = [[0 for _ in edges] for _ in range(vertices)]
    for column, (start, end) in enumerate(edges):
        boundary1[start][column] = -1
        boundary1[end][column] = 1
    boundary2 = [[0 for _ in triangles] for _ in edges]
    for column, (first, second, third) in enumerate(triangles):
        boundary2[edge_index[(first, second)]][column] = 1
        boundary2[edge_index[(second, third)]][column] = 1
        boundary2[edge_index[(first, third)]][column] = -1
    return boundary1, boundary2


def _betti_numbers(
    vertices: int,
    edges: list[tuple[int, int]],
    triangles: list[tuple[int, int, int]],
) -> list[int]:
    boundary1, boundary2 = _boundary_matrices(vertices, edges, triangles)
    rank1 = sp.Matrix(boundary1).rank() if edges else 0
    rank2 = sp.Matrix(boundary2).rank() if triangles else 0
    return [
        vertices - rank1,
        len(edges) - rank1 - rank2,
        len(triangles) - rank2,
    ]


def _parse_inputs(
    spec: Mapping[str, Any],
) -> tuple[int, list[tuple[int, int]], list[tuple[int, int, int]]]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") not in {
        "simplicial_complex_homology",
        "error_detection_simplicial_homology",
    }:
        raise CandidateParseError("unexpected task_type for simplicial verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    vertices = inputs.get("vertices")
    raw_edges = inputs.get("edges")
    raw_triangles = inputs.get("triangles")
    if (
        isinstance(vertices, bool)
        or not isinstance(vertices, int)
        or not 1 <= vertices <= 12
        or not isinstance(raw_edges, list)
        or not isinstance(raw_triangles, list)
    ):
        raise CandidateParseError("invalid simplicial complex dimensions")
    edges: list[tuple[int, int]] = []
    for edge in raw_edges:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in edge)
            or not 0 <= edge[0] < edge[1] < vertices
        ):
            raise CandidateParseError("edges must be sorted vertex pairs")
        edges.append((edge[0], edge[1]))
    if edges != sorted(set(edges)):
        raise CandidateParseError("edges must be lexicographically ordered and unique")
    triangles: list[tuple[int, int, int]] = []
    edge_set = set(edges)
    for triangle in raw_triangles:
        if (
            not isinstance(triangle, list)
            or len(triangle) != 3
            or any(isinstance(v, bool) or not isinstance(v, int) for v in triangle)
            or not 0 <= triangle[0] < triangle[1] < triangle[2] < vertices
            or any(edge not in edge_set for edge in combinations(triangle, 2))
        ):
            raise CandidateParseError("triangles must be closed sorted vertex triples")
        triangles.append((triangle[0], triangle[1], triangle[2]))
    if triangles != sorted(set(triangles)):
        raise CandidateParseError("triangles must be lexicographically ordered and unique")
    return vertices, edges, triangles


def _matrix_value(value: object, *, rows: int, columns: int, label: str) -> list[list[int]]:
    if not isinstance(value, list) or len(value) != rows:
        raise CandidateParseError(f"{label} has incorrect row count")
    matrix = []
    for row in value:
        if not isinstance(row, list) or len(row) != columns:
            raise CandidateParseError(f"{label} has incorrect column count")
        if any(isinstance(entry, bool) or not isinstance(entry, int) for entry in row):
            raise CandidateParseError(f"{label} entries must be integers")
        matrix.append(list(row))
    return matrix


@register_verifier
class SimplicialComplexHomologyVerifier(SpecVerifierBase):
    verifier_id = "msc55_simplicial_complex_homology_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        vertices, edges, triangles = _parse_inputs(spec)
        candidate = parse_json_answer(candidate_answer)
        required = {
            "boundary_1",
            "boundary_2",
            "euler_characteristic",
            "betti_numbers",
        }
        if not isinstance(candidate, dict) or set(candidate) != required:
            raise CandidateParseError("candidate does not match the simplicial schema")
        boundary1 = _matrix_value(
            candidate["boundary_1"],
            rows=vertices,
            columns=len(edges),
            label="boundary_1",
        )
        boundary2 = _matrix_value(
            candidate["boundary_2"],
            rows=len(edges),
            columns=len(triangles),
            label="boundary_2",
        )
        euler = candidate["euler_characteristic"]
        betti = candidate["betti_numbers"]
        if isinstance(euler, bool) or not isinstance(euler, int):
            raise CandidateParseError("euler_characteristic must be an integer")
        if (
            not isinstance(betti, list)
            or len(betti) != 3
            or any(isinstance(value, bool) or not isinstance(value, int) for value in betti)
        ):
            raise CandidateParseError("betti_numbers must contain three integers")
        expected1, expected2 = _boundary_matrices(vertices, edges, triangles)
        expected_betti = _betti_numbers(vertices, edges, triangles)
        expected_euler = vertices - len(edges) + len(triangles)
        if boundary1 != expected1 or boundary2 != expected2:
            raise CandidateParseError("incorrect boundary matrix")
        if euler != expected_euler:
            raise CandidateParseError("incorrect Euler characteristic")
        if betti != expected_betti:
            raise CandidateParseError("incorrect Betti numbers")
        if (sp.Matrix(boundary1) * sp.Matrix(boundary2)).applyfunc(
            lambda value: sp.expand(value)
        ) != sp.zeros(vertices, len(triangles)):
            raise CandidateParseError("boundary composition is nonzero")
        level, step_checks = verify_optional_steps(
            steps, _simplicial_steps(vertices, edges, triangles)
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("boundary_matrices_verified", "euler_and_betti_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[int, list[tuple[int, int]], list[tuple[int, int, int]]]:
        return _parse_inputs(spec)
