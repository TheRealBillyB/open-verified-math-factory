from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_LO_SHU = ((8, 1, 6), (3, 5, 7), (4, 9, 2))
_DESIGN_TASK_TYPE = "msc05_design_completion"
_GRAPH_TASK_TYPE = "msc05_graph_spanning_paths"
_MAX_GRAPH_VERTICES = 9
_MAX_EDGE_WEIGHT = 10_000
_MAX_MAGIC_MAGNITUDE = 1_000_000


def _bounded_integer(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside the safe range")
    return value


def _integer_from_fraction(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    fraction = fraction_value(value, label=label)
    if fraction.denominator != 1:
        raise CandidateParseError(f"{label} must be an integer")
    integer = fraction.numerator
    if not minimum <= integer <= maximum:
        raise CandidateParseError(f"{label} is outside the safe range")
    return integer


def _lo_shu_variant(rotation: int, reflected: bool) -> list[list[int]]:
    grid = [list(row) for row in _LO_SHU]
    if reflected:
        grid = [list(reversed(row)) for row in grid]
    for _ in range(rotation):
        grid = [list(row) for row in zip(*grid[::-1], strict=True)]
    return grid


def _line_sums(grid: list[list[int]]) -> tuple[list[int], list[int], list[int]]:
    row_sums = [sum(row) for row in grid]
    column_sums = [sum(grid[row][column] for row in range(3)) for column in range(3)]
    diagonal_sums = [
        grid[0][0] + grid[1][1] + grid[2][2],
        grid[0][2] + grid[1][1] + grid[2][0],
    ]
    return row_sums, column_sums, diagonal_sums


def _require_permutation(value: object, *, n: int, label: str) -> list[int]:
    if not isinstance(value, list) or len(value) != n:
        raise CandidateParseError(f"{label} must be a length-n list")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise CandidateParseError(f"{label} entries must be integers")
    if sorted(value) != list(range(n)):
        raise CandidateParseError(f"{label} must be a permutation of 0..n-1")
    return value


def _hidden_cell(value: object, *, rows: int, columns: int) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise CandidateParseError("hidden_cell must be a [row,column] pair")
    row = _bounded_integer(
        value[0],
        label="hidden row",
        minimum=0,
        maximum=rows - 1,
    )
    column = _bounded_integer(
        value[1],
        label="hidden column",
        minimum=0,
        maximum=columns - 1,
    )
    return row, column


def _spanning_tree_data(
    n: int,
    edges: list[list[int]],
) -> tuple[list[list[int]], list[list[int]], int]:
    laplacian = [[0] * n for _ in range(n)]
    for u, v, _weight in edges:
        laplacian[u][u] += 1
        laplacian[v][v] += 1
        laplacian[u][v] -= 1
        laplacian[v][u] -= 1
    cofactor = [row[:-1] for row in laplacian[:-1]]
    determinant = int(sp.Matrix(cofactor).det())
    return laplacian, cofactor, determinant


def _connected(n: int, edges: list[list[int]]) -> bool:
    adjacency = [[] for _ in range(n)]
    for u, v, _weight in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    reached = {0}
    stack = [0]
    while stack:
        vertex = stack.pop()
        for neighbor in adjacency[vertex]:
            if neighbor not in reached:
                reached.add(neighbor)
                stack.append(neighbor)
    return len(reached) == n


def _floyd_warshall_distances(n: int, edges: list[list[int]]) -> list[int]:
    distances: list[list[int | None]] = [[None] * n for _ in range(n)]
    for vertex in range(n):
        distances[vertex][vertex] = 0
    for u, v, weight in edges:
        current = distances[u][v]
        if current is None or weight < current:
            distances[u][v] = weight
            distances[v][u] = weight
    for intermediate in range(n):
        for source in range(n):
            source_to_intermediate = distances[source][intermediate]
            if source_to_intermediate is None:
                continue
            for target in range(n):
                intermediate_to_target = distances[intermediate][target]
                if intermediate_to_target is None:
                    continue
                candidate = source_to_intermediate + intermediate_to_target
                current = distances[source][target]
                if current is None or candidate < current:
                    distances[source][target] = candidate
    if any(distance is None for distance in distances[0]):
        raise CandidateParseError("graph must be connected")
    return [int(distance) for distance in distances[0]]


@register_verifier
class DesignCompletionVerifier(L3SpecVerifierBase):
    verifier_id = "msc05_design_completion_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != _DESIGN_TASK_TYPE:
            raise CandidateParseError("unexpected task_type for design verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "bibd":
            return self._derive_bibd(inputs)
        if mode == "latin":
            return self._derive_latin(inputs)
        if mode == "magic":
            return self._derive_magic(inputs)
        raise CandidateParseError("unsupported design-completion mode")

    @staticmethod
    def _derive_bibd(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        v = _bounded_integer(inputs.get("v"), label="v", minimum=3, maximum=12)
        k = _bounded_integer(inputs.get("k"), label="k", minimum=2, maximum=4)
        if k > v - 1:
            raise CandidateParseError("k must be at most v-1")
        b = math.comb(v, k)
        r = math.comb(v - 1, k - 1)
        lambda_parameter = math.comb(v - 2, k - 2)
        expected_parameters = {"v": v, "k": k, "b": b, "r": r, "lambda": lambda_parameter}

        missing_parameter = inputs.get("missing_parameter")
        if missing_parameter is not None and (
            not isinstance(missing_parameter, str) or missing_parameter not in {"b", "r", "lambda"}
        ):
            raise CandidateParseError("invalid missing_parameter")

        given_value = inputs.get("given")
        if given_value is None:
            given = {"v": v, "k": k}
        elif isinstance(given_value, Mapping):
            if any(key not in expected_parameters for key in given_value):
                raise CandidateParseError("given contains an unknown parameter")
            given = dict(given_value)
            for key, value in given.items():
                exact = _integer_from_fraction(
                    value,
                    label=f"given {key}",
                    minimum=0,
                    maximum=1_000_000,
                )
                if exact != expected_parameters[key]:
                    raise CandidateParseError("given parameters are inconsistent")
            if given.get("v", v) != v or given.get("k", k) != k:
                raise CandidateParseError("given v and k are inconsistent")
        else:
            raise CandidateParseError("given must be an object")
        if missing_parameter is not None and missing_parameter in given:
            raise CandidateParseError("the missing parameter must not be given")

        identities_hold = b * k == v * r and r * (k - 1) == lambda_parameter * (v - 1)
        answer = {
            "mode": "bibd",
            "b": b,
            "r": r,
            "lambda": lambda_parameter,
            "identities_hold": identities_hold,
            "pair_replication": lambda_parameter,
        }
        steps = (
            step_text(
                "complete_design_completion",
                missing_parameter=missing_parameter,
                given=given,
                v=v,
                k=k,
                b=b,
                r=r,
                lambda_parameter=lambda_parameter,
            ),
            step_text(
                "design_identities",
                bk=b * k,
                vr=v * r,
                r_k_minus_1=r * (k - 1),
                lambda_v_minus_1=lambda_parameter * (v - 1),
                identities_hold=identities_hold,
            ),
            step_text(
                "pair_replication",
                value=lambda_parameter,
                exact=fraction_text(Fraction(lambda_parameter)),
            ),
        )
        return answer, steps

    @staticmethod
    def _derive_latin(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        n = _bounded_integer(inputs.get("n"), label="n", minimum=3, maximum=8)
        row_permutation = _require_permutation(
            inputs.get("row_permutation"),
            n=n,
            label="row_permutation",
        )
        column_permutation = _require_permutation(
            inputs.get("column_permutation"),
            n=n,
            label="column_permutation",
        )
        symbol_permutation = _require_permutation(
            inputs.get("symbol_permutation"),
            n=n,
            label="symbol_permutation",
        )
        hidden_row, hidden_column = _hidden_cell(
            inputs.get("hidden_cell"),
            rows=n,
            columns=n,
        )
        grid = inputs.get("grid")
        if not isinstance(grid, list) or len(grid) != n:
            raise CandidateParseError("grid must have n rows")
        completed = [
            [
                symbol_permutation[(row_permutation[row] + column_permutation[column]) % n]
                for column in range(n)
            ]
            for row in range(n)
        ]
        null_count = 0
        for row in range(n):
            grid_row = grid[row]
            if not isinstance(grid_row, list) or len(grid_row) != n:
                raise CandidateParseError("grid must be n by n")
            for column in range(n):
                cell = grid_row[column]
                if row == hidden_row and column == hidden_column:
                    if cell is not None:
                        raise CandidateParseError("the hidden cell must be null")
                    null_count += 1
                    continue
                value = _bounded_integer(
                    cell,
                    label="visible grid entry",
                    minimum=0,
                    maximum=n - 1,
                )
                if value != completed[row][column]:
                    raise CandidateParseError("grid does not match the permutations")
        if null_count != 1:
            raise CandidateParseError("grid must contain exactly one hidden cell")
        missing = completed[hidden_row][hidden_column]
        completed_row = completed[hidden_row][:]
        completed_column = [completed[row][hidden_column] for row in range(n)]
        row_symbols_ok = sorted(completed_row) == list(range(n))
        column_symbols_ok = sorted(completed_column) == list(range(n))
        answer = {
            "missing": missing,
            "completed_row": completed_row,
            "completed_column": completed_column,
            "row_symbols_ok": row_symbols_ok,
            "column_symbols_ok": column_symbols_ok,
        }
        steps = (
            step_text(
                "latin_permutations",
                n=n,
                row_permutation=row_permutation,
                column_permutation=column_permutation,
                symbol_permutation=symbol_permutation,
            ),
            step_text(
                "latin_completion",
                hidden_cell=[hidden_row, hidden_column],
                missing=missing,
                completed_row=completed_row,
                completed_column=completed_column,
            ),
            step_text(
                "latin_line_checks",
                row_symbols_ok=row_symbols_ok,
                column_symbols_ok=column_symbols_ok,
            ),
        )
        return answer, steps

    @staticmethod
    def _derive_magic(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        rotation = _bounded_integer(
            inputs.get("rotation"),
            label="rotation",
            minimum=0,
            maximum=3,
        )
        reflected = inputs.get("reflected")
        if not isinstance(reflected, bool):
            raise CandidateParseError("reflected must be boolean")
        scale = _bounded_integer(
            inputs.get("scale"),
            label="scale",
            minimum=1,
            maximum=100,
        )
        offset = _bounded_integer(
            inputs.get("offset"),
            label="offset",
            minimum=-1000,
            maximum=1000,
        )
        if offset == 0:
            raise CandidateParseError("offset must be nonzero")
        hidden_row, hidden_column = _hidden_cell(
            inputs.get("hidden_cell"),
            rows=3,
            columns=3,
        )
        grid = inputs.get("grid")
        if not isinstance(grid, list) or len(grid) != 3:
            raise CandidateParseError("magic grid must have three rows")
        scale_fraction = Fraction(scale)
        offset_fraction = Fraction(offset)
        variant = _lo_shu_variant(rotation, reflected)
        completed = [
            [int(scale_fraction * value + offset_fraction) for value in row] for row in variant
        ]
        null_count = 0
        for row in range(3):
            grid_row = grid[row]
            if not isinstance(grid_row, list) or len(grid_row) != 3:
                raise CandidateParseError("magic grid must be 3 by 3")
            for column in range(3):
                cell = grid_row[column]
                if row == hidden_row and column == hidden_column:
                    if cell is not None:
                        raise CandidateParseError("the hidden cell must be null")
                    null_count += 1
                    continue
                value = _bounded_integer(
                    cell,
                    label="visible grid entry",
                    minimum=-_MAX_MAGIC_MAGNITUDE,
                    maximum=_MAX_MAGIC_MAGNITUDE,
                )
                if value != completed[row][column]:
                    raise CandidateParseError("magic grid does not match the Lo Shu transform")
        if null_count != 1:
            raise CandidateParseError("magic grid must contain exactly one hidden cell")
        missing = completed[hidden_row][hidden_column]
        row_sums, column_sums, diagonal_sums = _line_sums(completed)
        magic_constant = scale * 15 + 3 * offset
        is_magic = set(row_sums + column_sums + diagonal_sums) == {magic_constant}
        answer = {
            "magic_constant": magic_constant,
            "row_sums": row_sums,
            "column_sums": column_sums,
            "diagonal_sums": diagonal_sums,
            "missing_value": missing,
            "is_magic": is_magic,
        }
        steps = (
            step_text(
                "lo_shu_transform",
                rotation=rotation,
                reflected=reflected,
                scale=scale,
                offset=offset,
                base_magic_constant=15,
                magic_constant=magic_constant,
            ),
            step_text(
                "magic_line_sums",
                row_sums=row_sums,
                column_sums=column_sums,
                diagonal_sums=diagonal_sums,
            ),
            step_text(
                "magic_completion",
                hidden_cell=[hidden_row, hidden_column],
                missing_value=missing,
                is_magic=is_magic,
            ),
        )
        return answer, steps


@register_verifier
class GraphSpanningPathsVerifier(L3SpecVerifierBase):
    verifier_id = "msc05_graph_spanning_paths_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != _GRAPH_TASK_TYPE:
            raise CandidateParseError("unexpected task_type for graph verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        n = _bounded_integer(
            inputs.get("n"),
            label="n",
            minimum=3,
            maximum=_MAX_GRAPH_VERTICES,
        )
        source = inputs.get("source", 0)
        if isinstance(source, bool) or source != 0:
            raise CandidateParseError("source must be vertex 0")
        raw_edges = inputs.get("edges")
        maximum_edges = n * (n - 1) // 2
        if (
            not isinstance(raw_edges, list)
            or len(raw_edges) < n - 1
            or len(raw_edges) > maximum_edges
        ):
            raise CandidateParseError("edges must be a bounded adjacency edge list")
        seen_pairs: set[tuple[int, int]] = set()
        edges: list[list[int]] = []
        for index, raw_edge in enumerate(raw_edges):
            if not isinstance(raw_edge, list) or len(raw_edge) != 3:
                raise CandidateParseError(f"edge {index} must be [u,v,w]")
            u = _bounded_integer(
                raw_edge[0],
                label=f"edge {index} u",
                minimum=0,
                maximum=n - 1,
            )
            v = _bounded_integer(
                raw_edge[1],
                label=f"edge {index} v",
                minimum=0,
                maximum=n - 1,
            )
            weight = _integer_from_fraction(
                raw_edge[2],
                label=f"edge {index} weight",
                minimum=1,
                maximum=_MAX_EDGE_WEIGHT,
            )
            if u == v:
                raise CandidateParseError("self-loops are not allowed")
            pair = (min(u, v), max(u, v))
            if pair in seen_pairs:
                raise CandidateParseError("duplicate undirected edges are not allowed")
            seen_pairs.add(pair)
            edges.append([u, v, weight])
        if not _connected(n, edges):
            raise CandidateParseError("graph must be connected")
        edges.sort(key=lambda edge: (edge[0], edge[1]))
        laplacian, cofactor, spanning_trees = _spanning_tree_data(n, edges)
        if spanning_trees <= 0:
            raise CandidateParseError("Kirchhoff determinant must be positive")
        distances = _floyd_warshall_distances(n, edges)
        answer = {
            "spanning_trees": spanning_trees,
            "distances": distances,
            "source": 0,
        }
        steps = (
            step_text("graph_laplacian", n=n, laplacian=laplacian),
            step_text(
                "kirchhoff_tree_count",
                cofactor=cofactor,
                determinant=spanning_trees,
                spanning_trees=spanning_trees,
            ),
            step_text(
                "floyd_warshall_distances",
                source=0,
                distances=distances,
            ),
        )
        return answer, steps


@register_verifier
class TuranGraphVerifier(L3SpecVerifierBase):
    verifier_id = "msc05_turan_graph_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "turan_graph":
            raise CandidateParseError("unexpected task_type for Turan graph verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        size = _bounded_integer(inputs.get("n"), label="n", minimum=2, maximum=9)
        part_count = _bounded_integer(
            inputs.get("r"),
            label="r",
            minimum=1,
            maximum=size,
        )
        vertex_order = inputs.get("vertex_order")
        if (
            not isinstance(vertex_order, list)
            or len(vertex_order) != size
            or any(
                isinstance(vertex, bool) or not isinstance(vertex, int) for vertex in vertex_order
            )
            or sorted(vertex_order) != list(range(size))
        ):
            raise CandidateParseError("vertex_order must be a permutation of 0..n-1")
        parts = [[] for _ in range(part_count)]
        for position, vertex in enumerate(vertex_order):
            parts[position % part_count].append(vertex)
        for part in parts:
            part.sort()
        part_sizes = [len(part) for part in parts]
        edge_count = size * (size - 1) // 2 - sum(
            part_size * (part_size - 1) // 2 for part_size in part_sizes
        )
        independence = max(part_sizes)
        answer = {
            "parts": parts,
            "part_sizes": part_sizes,
            "edge_count": edge_count,
            "independence_number": independence,
            "clique_number": part_count,
            "chromatic_number": part_count,
        }
        steps = (
            step_text(
                "turan_partition",
                vertex_order=list(vertex_order),
                parts=parts,
                part_sizes=part_sizes,
            ),
            step_text(
                "turan_edge_count",
                edge_count=edge_count,
                independence_number=independence,
            ),
            step_text(
                "turan_invariants",
                clique_number=part_count,
                chromatic_number=part_count,
            ),
        )
        return answer, steps
