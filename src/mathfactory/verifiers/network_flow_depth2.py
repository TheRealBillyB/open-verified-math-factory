from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from itertools import combinations
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import L3SpecVerifierBase, assert_json_equal, step_text


def _canonical_min_cut(
    n: int,
    edges: list[list[int]],
    max_flow: int,
) -> tuple[list[int], int]:
    best_side: list[int] | None = None
    for extra_count in range(n - 1):
        for extra in combinations(range(1, n - 1), extra_count):
            source_side = [0, *extra]
            source_set = set(source_side)
            capacity_across = sum(
                cap for u, v, cap in edges if u in source_set and v not in source_set
            )
            if capacity_across != max_flow:
                continue
            if best_side is None or source_side < best_side:
                best_side = source_side
    if best_side is None:
        raise CandidateParseError("network has no cut attaining the max-flow value")
    return best_side, max_flow


def _edmonds_flow(n: int, edges: list[list[int]]) -> tuple[int, list[list[int]]]:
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
        assert amount is not None
        node = n - 1
        while node:
            previous = parent[node]
            flow[previous][node] += amount
            flow[node][previous] -= amount
            node = previous
        value += amount
    flow_edges = [[u, v, flow[u][v]] for u, v, _cap in edges if flow[u][v] > 0]
    return value, flow_edges


def _dinic_max_flow(n: int, edges: list[list[int]]) -> int:
    graph: list[list[list[int]]] = [[] for _ in range(n)]
    for u, v, cap in edges:
        graph[u].append([v, cap, len(graph[v])])
        graph[v].append([u, 0, len(graph[u]) - 1])
    flow_value = 0
    while True:
        level = [-1] * n
        level[0] = 0
        queue = deque([0])
        while queue:
            node = queue.popleft()
            for nxt, cap, _reverse in graph[node]:
                if cap > 0 and level[nxt] == -1:
                    level[nxt] = level[node] + 1
                    queue.append(nxt)
        if level[n - 1] == -1:
            return flow_value
        work = [0] * n

        def send(
            node: int,
            available: int,
            graph: list[list[list[int]]] = graph,
            level: list[int] = level,
            work: list[int] = work,
        ) -> int:
            if node == n - 1:
                return available
            while work[node] < len(graph[node]):
                edge = graph[node][work[node]]
                nxt, cap, reverse = edge
                if cap > 0 and level[nxt] == level[node] + 1:
                    pushed = send(nxt, min(available, cap))
                    if pushed:
                        edge[1] -= pushed
                        graph[nxt][reverse][1] += pushed
                        return pushed
                work[node] += 1
            return 0

        while True:
            pushed = send(0, 10**9)
            if not pushed:
                break
            flow_value += pushed


def _flow_checks(
    n: int,
    edges: list[list[int]],
    flow_edges: object,
    max_flow: int,
) -> bool:
    if not isinstance(flow_edges, list):
        return False
    edge_order = [(u, v) for u, v, _cap in edges]
    flow_map = {edge: 0 for edge in edge_order}
    previous_index = -1
    for entry in flow_edges:
        if not isinstance(entry, list) or len(entry) != 3:
            return False
        u, v, amount = entry
        if (
            any(isinstance(node, bool) or not isinstance(node, int) for node in (u, v))
            or not 0 <= u < n
            or not 0 <= v < n
            or (u, v) not in flow_map
            or isinstance(amount, bool)
            or not isinstance(amount, int)
            or amount <= 0
        ):
            return False
        index = edge_order.index((u, v))
        if index <= previous_index:
            return False
        previous_index = index
        flow_map[(u, v)] = amount
    capacity = {(u, v): cap for u, v, cap in edges}
    if any(amount > capacity[edge] for edge, amount in flow_map.items()):
        return False
    for node in range(1, n - 1):
        incoming = sum(amount for (u, v), amount in flow_map.items() if v == node)
        outgoing = sum(amount for (u, v), amount in flow_map.items() if u == node)
        if incoming != outgoing:
            return False
    source_net = sum(amount for (u, v), amount in flow_map.items() if u == 0) - sum(
        amount for (u, v), amount in flow_map.items() if v == 0
    )
    sink_net = sum(amount for (u, v), amount in flow_map.items() if v == n - 1) - sum(
        amount for (u, v), amount in flow_map.items() if u == n - 1
    )
    return source_net == max_flow and sink_net == max_flow


@register_verifier
class NetworkFlowVerifier(L3SpecVerifierBase):
    verifier_id = "msc90_network_flow_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "network_flow":
            raise CandidateParseError("unexpected task_type for network-flow verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        n = inputs.get("n")
        source = inputs.get("source")
        sink = inputs.get("sink")
        raw_edges = inputs.get("edges")
        if (
            isinstance(n, bool)
            or not isinstance(n, int)
            or not 2 <= n <= 9
            or source != 0
            or sink != n - 1
            or not isinstance(raw_edges, list)
            or len(raw_edges) > n * (n - 1)
        ):
            raise CandidateParseError("invalid network inputs")
        edges = []
        seen = set()
        for entry in raw_edges:
            if not isinstance(entry, list) or len(entry) != 3:
                raise CandidateParseError("network edges must be [u,v,c] triples")
            u, v, cap = entry
            if (
                any(isinstance(value, bool) or not isinstance(value, int) for value in (u, v, cap))
                or not 0 <= u < n
                or not 0 <= v < n
                or u == v
                or not 1 <= cap <= 1000
                or (u, v) in seen
            ):
                raise CandidateParseError("invalid network edge")
            seen.add((u, v))
            edges.append([u, v, cap])
        max_flow, flow_edges = _edmonds_flow(n, edges)
        independent_max = _dinic_max_flow(n, edges)
        if independent_max != max_flow:
            raise CandidateParseError("independent max-flow check failed")
        cut_side, cut_capacity = _canonical_min_cut(n, edges, max_flow)
        if not _flow_checks(n, edges, flow_edges, max_flow):
            raise CandidateParseError("flow witness violates capacity or conservation")
        answer = {
            "max_flow": max_flow,
            "min_cut_capacity": cut_capacity,
            "min_cut_source_side": cut_side,
            "flow_edges": flow_edges,
        }
        steps = (
            step_text("flow_witness", value=flow_edges),
            step_text("max_flow", value=max_flow),
            step_text(
                "min_cut",
                source_side=cut_side,
                capacity=cut_capacity,
            ),
            step_text("flow_checks", conservation=True, capacity=True),
        )
        return answer, steps

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: object = None,
    ) -> object:
        expected_answer, expected_steps = self.derive_solution(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != set(expected_answer):
            raise CandidateParseError("candidate answer fields do not match")
        for field in ("max_flow", "min_cut_capacity", "min_cut_source_side"):
            assert_json_equal(
                candidate[field],
                expected_answer[field],
                label=field,
            )
        edges = spec["inputs"]["edges"]
        max_flow = expected_answer["max_flow"]
        if not _flow_checks(
            n=spec["inputs"]["n"],
            edges=edges,
            flow_edges=candidate["flow_edges"],
            max_flow=max_flow,
        ):
            raise CandidateParseError("flow witness is not a maximum flow")
        checks = ["answer_verified"]
        if steps:
            if isinstance(steps, str) or len(steps) != len(expected_steps):
                raise CandidateParseError("step count does not match the derivation")
            parsed_steps = []
            for index, supplied in enumerate(steps):
                try:
                    parsed_steps.append(parse_json_answer(supplied))
                except CandidateParseError as exc:
                    raise CandidateParseError(f"step {index} is not valid canonical JSON") from exc
            witness_step = parsed_steps[0]
            if (
                not isinstance(witness_step, dict)
                or set(witness_step) != {"step", "value"}
                or witness_step.get("step") != "flow_witness"
                or witness_step.get("value") != candidate["flow_edges"]
                or not _flow_checks(
                    n=spec["inputs"]["n"],
                    edges=edges,
                    flow_edges=witness_step.get("value"),
                    max_flow=max_flow,
                )
            ):
                raise CandidateParseError("flow_witness step is not a maximum flow")
            for index in range(1, len(expected_steps)):
                assert_json_equal(
                    parsed_steps[index],
                    parse_json_answer(expected_steps[index]),
                    label=f"step {index}",
                )
            checks.extend(("steps_parsed", "steps_verified"))
            level = VerificationLevel.L3_STEPS_SYMBOLIC
        else:
            level = VerificationLevel.L2_ANSWER_SYMBOLIC
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=checks,
        )
