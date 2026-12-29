from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_DESIGN_MODES = ("bibd", "latin", "magic")
_LO_SHU = ((8, 1, 6), (3, 5, 7), (4, 9, 2))


def _latin_grid(
    n: int,
    row_permutation: list[int],
    column_permutation: list[int],
    symbol_permutation: list[int],
) -> list[list[int]]:
    return [
        [
            symbol_permutation[(row_permutation[row] + column_permutation[column]) % n]
            for column in range(n)
        ]
        for row in range(n)
    ]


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


def _floyd_warshall(n: int, edges: list[list[int]]) -> list[int]:
    infinity = 10**15
    distances = [[infinity] * n for _ in range(n)]
    for vertex in range(n):
        distances[vertex][vertex] = 0
    for u, v, weight in edges:
        distances[u][v] = min(distances[u][v], weight)
        distances[v][u] = min(distances[v][u], weight)
    for intermediate in range(n):
        for source in range(n):
            for target in range(n):
                through = distances[source][intermediate] + distances[intermediate][target]
                if through < distances[source][target]:
                    distances[source][target] = through
    if any(distance >= infinity for distance in distances[0]):
        raise ValueError("generated graph must be connected")
    return distances[0]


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


@register_generator
class DesignCompletionGenerator(L3SpecGenerator):
    generator_id = "msc05_design_completion_v1"
    verifier_id = "msc05_design_completion_verifier_v1"
    msc_codes = ("05B05",)
    msc_primary = "05"
    branch_name = "combinatorics_designs"
    framing_type = "symbolic"
    structure_family = "msc05_design_completion_family"
    seed_scope = "msc05_design_completion_family"
    answer_format = "json"
    difficulty_range = (1, 10)

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = _DESIGN_MODES[difficulty % 3]
        if mode == "bibd":
            return self._build_bibd(rng)
        if mode == "latin":
            return self._build_latin(rng)
        return self._build_magic(rng, difficulty)

    @staticmethod
    def _build_bibd(
        rng: random.Random,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        v = rng.randint(3, 12)
        k = rng.randint(2, min(4, v - 1))
        b_value = Fraction(math.comb(v, k))
        r_value = Fraction(math.comb(v - 1, k - 1))
        lambda_value = Fraction(math.comb(v - 2, k - 2))
        if b_value.denominator != 1 or r_value.denominator != 1:
            raise ArithmeticError("complete-design parameters must be integral")
        b = b_value.numerator
        r = r_value.numerator
        lambda_parameter = lambda_value.numerator
        missing_parameter = rng.choice(("b", "r", "lambda"))
        all_parameters = {"v": v, "k": k, "b": b, "r": r, "lambda": lambda_parameter}
        given = {
            key: value
            for key, value in all_parameters.items()
            if key in {"v", "k"} or key != missing_parameter
        }
        identities_hold = b * k == v * r and r_value * (k - 1) == lambda_value * (v - 1)
        answer = {
            "mode": "bibd",
            "b": b,
            "r": r,
            "lambda": lambda_parameter,
            "identities_hold": identities_hold,
            "pair_replication": lambda_parameter,
        }
        inputs = {
            "mode": "bibd",
            "v": v,
            "k": k,
            "missing_parameter": missing_parameter,
            "given": given,
        }
        spec = {
            "spec_version": 1,
            "task_type": "msc05_design_completion",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "mode",
                    "b",
                    "r",
                    "lambda",
                    "identities_hold",
                    "pair_replication",
                ],
            },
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
        structure_key = f"design_completion:bibd:v={v}:k={k}:missing={missing_parameter}"
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _build_latin(
        rng: random.Random,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = rng.randint(3, 8)
        row_permutation = list(range(n))
        column_permutation = list(range(n))
        symbol_permutation = list(range(n))
        rng.shuffle(row_permutation)
        rng.shuffle(column_permutation)
        rng.shuffle(symbol_permutation)
        hidden_row = rng.randrange(n)
        hidden_column = rng.randrange(n)
        completed = _latin_grid(
            n,
            row_permutation,
            column_permutation,
            symbol_permutation,
        )
        missing = completed[hidden_row][hidden_column]
        hidden_grid = [row[:] for row in completed]
        hidden_grid[hidden_row][hidden_column] = None
        completed_row = completed[hidden_row][:]
        completed_column = [completed[row][hidden_column] for row in range(n)]
        row_symbols_ok = sorted(completed_row) == list(range(n))
        column_symbols_ok = sorted(completed_column) == list(range(n))
        inputs = {
            "mode": "latin",
            "n": n,
            "row_permutation": row_permutation,
            "column_permutation": column_permutation,
            "symbol_permutation": symbol_permutation,
            "hidden_cell": [hidden_row, hidden_column],
            "grid": hidden_grid,
        }
        answer = {
            "missing": missing,
            "completed_row": completed_row,
            "completed_column": completed_column,
            "row_symbols_ok": row_symbols_ok,
            "column_symbols_ok": column_symbols_ok,
        }
        spec = {
            "spec_version": 1,
            "task_type": "msc05_design_completion",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "missing",
                    "completed_row",
                    "completed_column",
                    "row_symbols_ok",
                    "column_symbols_ok",
                ],
            },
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
        structure_key = (
            f"design_completion:latin:n={n}:rows={tuple(row_permutation)}"
            f":columns={tuple(column_permutation)}"
            f":symbols={tuple(symbol_permutation)}"
            f":hidden={hidden_row},{hidden_column}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _build_magic(
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        rotation = rng.randrange(4)
        reflected = bool(rng.randrange(2))
        scale = rng.randint(1, 5 + difficulty)
        offset = rng.randint(1, 10 + 10 * difficulty)
        hidden_row = rng.randrange(3)
        hidden_column = rng.randrange(3)
        base_variant = _lo_shu_variant(rotation, reflected)
        scale_fraction = Fraction(scale)
        offset_fraction = Fraction(offset)
        completed = [
            [int(scale_fraction * value + offset_fraction) for value in row] for row in base_variant
        ]
        missing = completed[hidden_row][hidden_column]
        hidden_grid = [row[:] for row in completed]
        hidden_grid[hidden_row][hidden_column] = None
        row_sums, column_sums, diagonal_sums = _line_sums(completed)
        magic_constant = scale * 15 + 3 * offset
        is_magic = set(row_sums + column_sums + diagonal_sums) == {magic_constant}
        inputs = {
            "mode": "magic",
            "rotation": rotation,
            "reflected": reflected,
            "scale": scale,
            "offset": offset,
            "hidden_cell": [hidden_row, hidden_column],
            "grid": hidden_grid,
        }
        answer = {
            "magic_constant": magic_constant,
            "row_sums": row_sums,
            "column_sums": column_sums,
            "diagonal_sums": diagonal_sums,
            "missing_value": missing,
            "is_magic": is_magic,
        }
        spec = {
            "spec_version": 1,
            "task_type": "msc05_design_completion",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "magic_constant",
                    "row_sums",
                    "column_sums",
                    "diagonal_sums",
                    "missing_value",
                    "is_magic",
                ],
            },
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
        structure_key = (
            f"design_completion:magic:rotation={rotation}:reflected={reflected}"
            f":scale={scale}:offset={offset}:hidden={hidden_row},{hidden_column}"
        )
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["mode"]
        if mode == "bibd":
            return (
                "A complete block design on v labeled points uses every k-subset "
                "of the points exactly once as a block. Its parameters are b "
                "blocks, replication r for each point, and lambda blocks through "
                "each pair of points. Here "
                f"v={values['v']}, k={values['k']}. The known parameters are "
                f"{json_answer(values['given'])}; the parameter "
                f"{values['missing_parameter']} is the completion target. Derive "
                "b=C(v,k), r=C(v-1,k-1), and lambda=C(v-2,k-2), verify "
                "b*k=v*r and r*(k-1)=lambda*(v-1), and report "
                "pair_replication as the number of blocks containing a fixed "
                "2-point subset. Return a JSON object with keys mode, b, r, "
                "lambda, identities_hold, and pair_replication."
            )
        if mode == "latin":
            return (
                f"A cyclic Latin square of order n={values['n']} uses symbols "
                f"0 through {values['n'] - 1}. Its entry in row i and column j is "
                "symbol_permutation[(row_permutation[i]+column_permutation[j]) "
                "mod n]. The row, column, and symbol permutations are "
                f"{values['row_permutation']}, {values['column_permutation']}, "
                f"and {values['symbol_permutation']}, respectively. The grid "
                f"{json_answer(values['grid'])} has its hidden cell marked null "
                f"at 0-based position {values['hidden_cell']}. Complete that row "
                "and column, and check whether each contains every symbol exactly "
                "once. Return a JSON object with keys missing, completed_row, "
                "completed_column, row_symbols_ok, and column_symbols_ok."
            )
        return (
            "A 3 by 3 magic square has equal sums on all three rows, all three "
            "columns, and its two main diagonals. Start with the Lo Shu square "
            "[[8,1,6],[3,5,7],[4,9,2]], reflect it when the reflection flag is "
            "true, rotate it clockwise by the stated number of quarter turns, "
            "then replace every entry x by scale*x+offset. Here "
            f"rotation={values['rotation']}, reflected={values['reflected']}, "
            f"scale={values['scale']}, and offset={values['offset']}. The "
            f"resulting grid {json_answer(values['grid'])} has null at 0-based "
            f"hidden cell {values['hidden_cell']}. Find the common magic "
            "constant, every row/column/diagonal sum, and the hidden value. "
            "Return a JSON object with keys magic_constant, row_sums, "
            "column_sums, diagonal_sums, missing_value, and is_magic."
        )


@register_generator
class DesignCompletionWordProblemGenerator(DesignCompletionGenerator):
    generator_id = "msc05_design_completion_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["mode"]
        if mode == "bibd":
            return (
                "A tournament organizer schedules every possible k-member panel "
                "from v volunteers exactly once. For such a complete design, b "
                "counts panels, r counts panels containing a fixed volunteer, and "
                "lambda counts panels containing a fixed pair. The organizer "
                f"has v={values['v']} volunteers and k={values['k']} people per "
                f"panel. The recorded values are {json_answer(values['given'])}; "
                f"{values['missing_parameter']} was left blank. Recover b, r, "
                "and lambda, check b*k=v*r and r*(k-1)=lambda*(v-1), and give "
                "pair_replication, the number of panels containing a fixed pair. "
                "Return JSON with keys mode, b, r, lambda, identities_hold, and "
                "pair_replication."
            )
        if mode == "latin":
            return (
                "A round-robin timetable is an n by n array using the symbols "
                f"0 through {values['n'] - 1}. Before one entry was erased, cell "
                "(i,j) was symbol_permutation[(row_permutation[i]+"
                "column_permutation[j]) mod n], with row permutation "
                f"{values['row_permutation']}, column permutation "
                f"{values['column_permutation']}, and symbol permutation "
                f"{values['symbol_permutation']}. The partially erased timetable "
                f"is {json_answer(values['grid'])}, where null is the erased "
                f"entry at 0-based cell {values['hidden_cell']}. Determine the "
                "missing symbol and the completed row and column. Check whether "
                "the row and column are each permutations of all n symbols. "
                "Return JSON with keys missing, completed_row, completed_column, "
                "row_symbols_ok, and column_symbols_ok."
            )
        return (
            "A puzzle display uses nine numbered tiles in three rows and three "
            "columns. A completed arrangement is magic exactly when its three "
            "row sums, three column sums, and two diagonal sums are all equal. "
            "This arrangement was made from the Lo Shu pattern "
            "[[8,1,6],[3,5,7],[4,9,2]] by applying reflection="
            f"{values['reflected']}, then {values['rotation']} clockwise quarter "
            f"turns, and finally x -> {values['scale']}*x+"
            f"{values['offset']}. The displayed grid "
            f"{json_answer(values['grid'])} has one entry replaced by null at "
            f"0-based cell {values['hidden_cell']}. Find the magic constant, all "
            "eight line sums, the hidden entry, and whether the completed grid "
            "is magic. Return JSON with keys magic_constant, row_sums, "
            "column_sums, diagonal_sums, missing_value, and is_magic."
        )


@register_generator
class GraphSpanningPathsGenerator(L3SpecGenerator):
    generator_id = "msc05_graph_spanning_paths_v1"
    verifier_id = "msc05_graph_spanning_paths_verifier_v1"
    msc_codes = ("05C05",)
    msc_primary = "05"
    branch_name = "combinatorics_graphs"
    framing_type = "symbolic"
    structure_family = "msc05_graph_spanning_paths_family"
    seed_scope = "msc05_graph_spanning_paths_family"
    answer_format = "json"
    difficulty_range = (1, 10)

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = rng.randint(3, 7)
        max_weight = 10 + 10 * difficulty
        edge_pairs = {(vertex, vertex + 1) for vertex in range(n - 1)}
        extra_probability = min(0.75, 0.30 + 0.04 * difficulty)
        for u in range(n):
            for v in range(u + 1, n):
                if (u, v) not in edge_pairs and rng.random() < extra_probability:
                    edge_pairs.add((u, v))
        edges = [[u, v, rng.randint(1, max_weight)] for u, v in sorted(edge_pairs)]
        distances = _floyd_warshall(n, edges)
        laplacian, cofactor, spanning_trees = _spanning_tree_data(n, edges)
        inputs = {"n": n, "source": 0, "edges": edges}
        answer = {
            "spanning_trees": spanning_trees,
            "distances": distances,
            "source": 0,
        }
        spec = {
            "spec_version": 1,
            "task_type": "msc05_graph_spanning_paths",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": ["spanning_trees", "distances", "source"],
            },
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
        structure_key = (
            f"graph_spanning_paths:n={n}:source=0"
            f":edges={tuple((u, v, weight) for u, v, weight in edges)}"
        )
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Consider an undirected connected simple graph on n={values['n']} "
            f"vertices labeled 0 through {values['n'] - 1}. Its weighted edge "
            f"list is {json_answer(values['edges'])}, where each [u,v,w] is an "
            "undirected edge between distinct 0-based vertices and w is a "
            "positive integer weight. Count spanning trees without using edge "
            "weights (each spanning tree counts once). Also compute shortest "
            f"path distances from source vertex {values['source']} using the "
            "weights. Return a JSON object with keys spanning_trees, distances "
            "(a length-n list in vertex order), and source."
        )


@register_generator
class GraphSpanningPathsWordProblemGenerator(GraphSpanningPathsGenerator):
    generator_id = "msc05_graph_spanning_paths_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"A network joins {values['n']} stations labeled 0 through "
            f"{values['n'] - 1}. The available two-way links are listed as "
            f"{json_answer(values['edges'])}; each [u,v,w] means one link between "
            "u and v with positive integer travel cost w, and no pair has more "
            "than one link. The network is connected. Find how many different "
            "spanning trees connect all stations, ignoring costs for this count. "
            "Then find the minimum travel cost from station "
            f"{values['source']} to every station, using 0 for the source itself. "
            "Return JSON with keys spanning_trees, distances (in station order), "
            "and source."
        )


@register_generator
class TuranGraphGenerator(L3SpecGenerator):
    generator_id = "msc05_turan_graph_v1"
    verifier_id = "msc05_turan_graph_verifier_v1"
    msc_codes = ("05D05",)
    msc_primary = "05"
    branch_name = "combinatorics_extremal_graphs"
    framing_type = "symbolic"
    structure_family = "msc05_turan_graph_family"
    seed_scope = "msc05_turan_graph_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 2
        part_count = rng.randint(1, size)
        vertex_order = list(range(size))
        rng.shuffle(vertex_order)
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
        clique = part_count
        chromatic = part_count
        inputs = {
            "n": size,
            "r": part_count,
            "vertex_order": vertex_order,
        }
        answer = {
            "parts": parts,
            "part_sizes": part_sizes,
            "edge_count": edge_count,
            "independence_number": independence,
            "clique_number": clique,
            "chromatic_number": chromatic,
        }
        spec = {
            "spec_version": 1,
            "task_type": "turan_graph",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "parts",
                    "part_sizes",
                    "edge_count",
                    "independence_number",
                    "clique_number",
                    "chromatic_number",
                ],
            },
        }
        steps = (
            step_text(
                "turan_partition",
                vertex_order=vertex_order,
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
                clique_number=clique,
                chromatic_number=chromatic,
            ),
        )
        structure_key = f"turan_graph:n={size}:r={part_count}:order={tuple(vertex_order)}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Form the Turan graph T_r(n) with n={values['n']} labeled vertices "
            f"and r={values['r']} parts. Use vertex_order="
            f"{values['vertex_order']} and assign the vertex at position i "
            "(0-based) to part i mod r; each part is an independent set and "
            "every pair of vertices in different parts is adjacent. Sort the "
            "vertex labels within each part and return parts in part-index "
            "order. Compute the part sizes, edge count, independence number, "
            "clique number, and chromatic number. Return a JSON object with "
            "keys parts, part_sizes, edge_count, independence_number, "
            "clique_number, and chromatic_number."
        )


@register_generator
class TuranGraphWordProblemGenerator(TuranGraphGenerator):
    generator_id = "msc05_turan_graph_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"A complete r-partite tournament has n={values['n']} players and "
            f"r={values['r']} groups. Order the players by "
            f"{values['vertex_order']} and assign position i to group i mod r; "
            "players in the same group have no edge, while players in different "
            "groups are adjacent. Sort labels within each group and list groups "
            "in index order. Find part_sizes, edge_count, independence_number, "
            "clique_number, and chromatic_number. Return JSON with keys parts, "
            "part_sizes, edge_count, independence_number, clique_number, and "
            "chromatic_number."
        )
