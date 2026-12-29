from __future__ import annotations

import random
from collections import deque
from itertools import combinations
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


def _max_flow(
    n: int,
    edges: list[list[int]],
) -> tuple[int, list[list[int]], list[list[int]]]:
    capacity = [[0] * n for _ in range(n)]
    for u, v, cap in edges:
        capacity[u][v] = cap
    flow = [[0] * n for _ in range(n)]
    value = 0
    while True:
        parent = [-1] * n
        parent[0] = 0
        queue = deque([0])
        while queue and parent[n - 1] == -1:
            node = queue.popleft()
            for nxt in range(n):
                if parent[nxt] == -1 and capacity[node][nxt] - flow[node][nxt] > 0:
                    parent[nxt] = node
                    queue.append(nxt)
        if parent[n - 1] == -1:
            break
        amount = None
        node = n - 1
        while node:
            previous = parent[node]
            residual = capacity[previous][node] - flow[previous][node]
            amount = residual if amount is None else min(amount, residual)
            node = previous
        if amount is None:
            break
        node = n - 1
        while node:
            previous = parent[node]
            flow[previous][node] += amount
            flow[node][previous] -= amount
            node = previous
        value += amount
    flow_edges = [[u, v, flow[u][v]] for u, v, _cap in edges if flow[u][v] > 0]
    cut_side: list[int] | None = None
    cut_capacity = None
    for extra_count in range(n - 1):
        for extra in combinations(range(1, n - 1), extra_count):
            source_side = [0, *extra]
            source_set = set(source_side)
            capacity_across = sum(
                cap for u, v, cap in edges if u in source_set and v not in source_set
            )
            if capacity_across != value:
                continue
            if cut_capacity is None or capacity_across < cut_capacity:
                cut_capacity = capacity_across
                cut_side = source_side
            elif capacity_across == cut_capacity and source_side < cut_side:
                cut_side = source_side
    if cut_side is None:
        source_side = [0]
        cut_capacity = sum(cap for u, v, cap in edges if u == 0 and v != 0)
        cut_side = source_side
    return value, flow_edges, cut_side


@register_generator
class NetworkFlowGenerator(L3SpecGenerator):
    generator_id = "msc90_network_flow_v1"
    verifier_id = "msc90_network_flow_verifier_v1"
    msc_codes = ("90B10",)
    msc_primary = "90"
    branch_name = "operations_research_networks"
    framing_type = "symbolic"
    structure_family = "msc90_network_flow_family"
    seed_scope = "msc90_network_flow_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 4 + difficulty // 3
        max_capacity = 10 + 5 * difficulty
        edge_map: dict[tuple[int, int], int] = {}
        for node in range(size - 1):
            edge_map[(node, node + 1)] = rng.randint(1, max_capacity)
        edge_probability = min(0.6, 0.2 + 0.04 * difficulty)
        for u in range(size):
            for v in range(size):
                if u == v or (u, v) in edge_map:
                    continue
                if rng.random() < edge_probability:
                    edge_map[(u, v)] = rng.randint(1, max_capacity)
        edges = [[u, v, capacity] for (u, v), capacity in sorted(edge_map.items())]
        max_flow, flow_edges, cut_side = _max_flow(size, edges)
        min_cut_capacity = sum(
            cap for u, v, cap in edges if u in set(cut_side) and v not in set(cut_side)
        )
        spec = {
            "spec_version": 1,
            "task_type": "network_flow",
            "inputs": {"n": size, "source": 0, "sink": size - 1, "edges": edges},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "max_flow",
                    "min_cut_capacity",
                    "min_cut_source_side",
                    "flow_edges",
                ],
            },
        }
        answer = {
            "max_flow": max_flow,
            "min_cut_capacity": min_cut_capacity,
            "min_cut_source_side": cut_side,
            "flow_edges": flow_edges,
        }
        steps = (
            step_text("flow_witness", value=flow_edges),
            step_text("max_flow", value=max_flow),
            step_text(
                "min_cut",
                source_side=cut_side,
                capacity=min_cut_capacity,
            ),
            step_text(
                "flow_checks",
                conservation=True,
                capacity=True,
            ),
        )
        structure_key = f"network_flow:n={size}:edges={tuple((u, v, cap) for u, v, cap in edges)}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A directed capacitated network has "
            f"n={values['n']} nodes labeled 0 through {values['n'] - 1}, source "
            f"{values['source']}, and sink {values['sink']}. Each edge [u,v,c] "
            "has directed capacity c and is listed in "
            f"{json_answer(values['edges'])}. Find an integral maximum flow and "
            "its value. Also find the lexicographically smallest sorted "
            "source-side node list among all minimum s-t cuts (the source side "
            "contains the source and excludes the sink), and its capacity. "
            "flow_edges lists [u,v,flow] for each input edge carrying positive "
            "flow in input-edge order. Return a JSON object with keys max_flow, "
            "min_cut_capacity, min_cut_source_side, and flow_edges. Flow must "
            "satisfy capacity bounds and conservation at every nonterminal node."
        )


@register_generator
class NetworkFlowWordProblemGenerator(NetworkFlowGenerator):
    generator_id = "msc90_network_flow_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A shipping network has nodes "
            f"0 through {values['n'] - 1}, source {values['source']}, sink "
            f"{values['sink']}, and directed capacities "
            f"{json_answer(values['edges'])}. Ship a maximum integral amount "
            "from source to sink. Report max_flow and flow_edges ([u,v,flow] "
            "for positive-flow input edges in input order). Among minimum cuts, "
            "report the lexicographically smallest sorted source-side node "
            "list and min_cut_capacity. Every nonterminal node must conserve "
            "flow and no edge may exceed its capacity. Return JSON with keys "
            "max_flow, min_cut_capacity, min_cut_source_side, and flow_edges."
        )
