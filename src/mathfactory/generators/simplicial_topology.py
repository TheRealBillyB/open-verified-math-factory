from __future__ import annotations

import json
import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator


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


@register_generator
class SimplicialComplexHomologyGenerator(L2SpecGenerator):
    generator_id = "msc55_simplicial_complex_homology_v1"
    verifier_id = "msc55_simplicial_complex_homology_verifier_v1"
    msc_codes = ("55U10",)
    msc_primary = "55"
    branch_name = "algebraic_topology_simplicial"
    framing_type = "symbolic"
    structure_family = "msc55_simplicial_complex_homology_family"
    seed_scope = "msc55_simplicial_complex_homology_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        vertex_count = 5 + difficulty // 2
        edges: set[tuple[int, int]] = set()
        for vertex in range(1, vertex_count):
            parent = rng.randrange(vertex)
            edges.add((parent, vertex))
        base_triangle = tuple(sorted(rng.sample(range(vertex_count), k=3)))
        edges.update(
            {
                (base_triangle[0], base_triangle[1]),
                (base_triangle[0], base_triangle[2]),
                (base_triangle[1], base_triangle[2]),
            }
        )
        for first in range(vertex_count):
            for second in range(first + 1, vertex_count):
                if (first, second) not in edges and rng.random() < 0.25:
                    edges.add((first, second))
        edge_list = sorted(edges)
        possible_triangles = [
            (first, second, third)
            for first in range(vertex_count)
            for second in range(first + 1, vertex_count)
            for third in range(second + 1, vertex_count)
            if (first, second) in edges and (first, third) in edges and (second, third) in edges
        ]
        triangles = [
            triangle
            for triangle in possible_triangles
            if triangle == base_triangle or rng.random() < min(0.15 * difficulty, 0.8)
        ]
        boundary1, boundary2 = _boundary_matrices(vertex_count, edge_list, triangles)
        betti = _betti_numbers(vertex_count, edge_list, triangles)
        euler = vertex_count - len(edge_list) + len(triangles)
        spec = {
            "spec_version": 1,
            "task_type": "simplicial_complex_homology",
            "inputs": {
                "vertices": vertex_count,
                "edges": [list(edge) for edge in edge_list],
                "triangles": [list(triangle) for triangle in triangles],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "boundary_1",
                    "boundary_2",
                    "euler_characteristic",
                    "betti_numbers",
                ],
            },
        }
        answer = json.dumps(
            {
                "boundary_1": boundary1,
                "boundary_2": boundary2,
                "euler_characteristic": euler,
                "betti_numbers": betti,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"simplicial_complex:V={vertex_count}:edges={tuple(edge_list)}"
            f":triangles={tuple(triangles)}"
        )
        return (
            spec,
            answer,
            _simplicial_steps(vertex_count, edge_list, triangles),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"A finite simplicial complex has vertices 0..{values['vertices'] - 1}, "
            f"edges {values['edges']} ordered lexicographically, and triangles "
            f"{values['triangles']} ordered lexicographically. Orient each edge "
            "[i,j] with i<j and each triangle [i,j,k] with boundary "
            "[j,k]-[i,k]+[i,j]. Compute boundary_1 (vertices x edges), "
            "boundary_2 (edges x triangles), the Euler characteristic, and "
            "rational Betti numbers [beta_0, beta_1, beta_2]. Return a JSON "
            "object with keys boundary_1, boundary_2, euler_characteristic, "
            "and betti_numbers, using the stated ordering."
        )


@register_generator
class SimplicialComplexHomologyWordProblemGenerator(SimplicialComplexHomologyGenerator):
    generator_id = "msc55_simplicial_complex_homology_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        edge_code = " ".join(f"e{first}{second}" for first, second in values["edges"])
        triangle_code = " ".join(
            f"t{first}{second}{third}" for first, second, third in values["triangles"]
        )
        return (
            "An abstract finite simplicial complex has vertex set "
            f"0..{values['vertices'] - 1}. Its edge set is {edge_code}, where "
            "eIJ denotes the undirected edge {I,J}; its triangle set is "
            f"{triangle_code}, where tIJK denotes the filled triangle "
            "{I,J,K}. Orient each edge eIJ with I<J and each triangle tIJK "
            "with boundary [J,K]-[I,K]+[I,J]. Find both boundary matrices, "
            "the Euler characteristic, and rational Betti numbers "
            "[beta_0,beta_1,beta_2]. Return JSON with keys boundary_1, "
            "boundary_2, euler_characteristic, and betti_numbers."
        )
