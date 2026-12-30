from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_MAX_QUEUE_STATE = 64
_MAX_GRID_SIZE = 32
_MAX_FTCS_STEPS = 64
_MAX_KNAPSACK_ITEMS = 32
_MAX_KNAPSACK_CAPACITY = 1024
_MAX_HUFFMAN_SYMBOLS = 64
_MAX_EXACT_PART = 1_000_000
_MAX_DIFFUSION_NUMBER = Fraction(1_000_000)


def _require_inputs(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    spec_version = spec.get("spec_version")
    if isinstance(spec_version, bool) or spec_version != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


def _bounded_int(value: object, *, minimum: int, maximum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} must lie in [{minimum},{maximum}]")
    return value


def _bounded_fraction(value: object, *, label: str, positive: bool = False) -> Fraction:
    exact = fraction_value(value, label=label)
    if abs(exact.numerator) > _MAX_EXACT_PART:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= exact.denominator <= _MAX_EXACT_PART:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    if positive and exact <= 0:
        raise CandidateParseError(f"{label} must be positive")
    return exact


# ---------------------------------------------------------------------------
# 60K25 queueing models


def _parse_queue_inputs(
    spec: Mapping[str, Any],
) -> tuple[str, Fraction, Fraction, int]:
    inputs = _require_inputs(spec, "queueing_model")
    mode = inputs.get("mode")
    if mode is None:
        mode = "mm1k" if "capacity" in inputs or "K" in inputs else "mm1"
    if mode not in ("mm1", "mm1k"):
        raise CandidateParseError("unknown queueing model mode")
    arrival = _bounded_fraction(inputs.get("lambda"), label="lambda", positive=True)
    service = _bounded_fraction(inputs.get("mu"), label="mu", positive=True)
    if mode == "mm1":
        if arrival >= service:
            raise CandidateParseError("an M/M/1 queue requires lambda < mu")
        raw_limit = inputs.get("state_count", inputs.get("N", inputs.get("n")))
        state_limit = _bounded_int(
            raw_limit,
            minimum=0,
            maximum=_MAX_QUEUE_STATE,
            label="state_count",
        )
    else:
        raw_limit = inputs.get("capacity", inputs.get("K", inputs.get("state_count")))
        state_limit = _bounded_int(
            raw_limit,
            minimum=1,
            maximum=_MAX_QUEUE_STATE,
            label="capacity",
        )
    return mode, arrival, service, state_limit


@register_verifier
class QueueingModelVerifier(L3SpecVerifierBase):
    verifier_id = "msc60_queueing_model_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        mode, arrival, service, state_limit = _parse_queue_inputs(spec)
        rho = arrival / service
        if mode == "mm1":
            normalizer = 1 - rho
            steady_state = [normalizer * rho**state for state in range(state_limit + 1)]
            blocking = Fraction(0)
            mean_queue_length = rho / (1 - rho)
            mean_wait = Fraction(1, 1) / (service - arrival)
            effective_arrival = arrival
        else:
            capacity = state_limit
            if rho == 1:
                steady_state = [Fraction(1, capacity + 1) for _ in range(capacity + 1)]
            else:
                normalizer = 1 - rho ** (capacity + 1)
                steady_state = [
                    (1 - rho) * rho**state / normalizer for state in range(capacity + 1)
                ]
            blocking = steady_state[-1]
            effective_arrival = arrival * (1 - blocking)
            mean_queue_length = sum(
                (Fraction(state) * probability for state, probability in enumerate(steady_state)),
                Fraction(0),
            )
            if effective_arrival == 0:
                raise CandidateParseError("effective arrival rate must be positive")
            mean_wait = mean_queue_length / effective_arrival
        difference = mean_queue_length - effective_arrival * mean_wait
        holds = difference == 0
        steady_text = [fraction_text(probability) for probability in steady_state]
        answer = {
            "traffic_intensity": fraction_text(rho),
            "steady_state": steady_text,
            "blocking_probability": fraction_text(blocking),
            "mean_queue_length": fraction_text(mean_queue_length),
            "mean_wait": fraction_text(mean_wait),
            "effective_arrival_rate": fraction_text(effective_arrival),
            "little_law_holds": holds,
            "little_law_difference": fraction_text(difference),
        }
        steps = (
            step_text(
                "normalized_distribution",
                traffic_intensity=fraction_text(rho),
                steady_state=steady_text,
                blocking_probability=fraction_text(blocking),
            ),
            step_text(
                "queue_metrics",
                mean_queue_length=fraction_text(mean_queue_length),
                mean_wait=fraction_text(mean_wait),
                effective_arrival_rate=fraction_text(effective_arrival),
            ),
            step_text(
                "little_law",
                little_law_holds=holds,
                little_law_difference=fraction_text(difference),
            ),
        )
        return answer, steps


# ---------------------------------------------------------------------------
# 65M06 FTCS heat scheme


def _parse_ftcs_inputs(
    spec: Mapping[str, Any],
) -> tuple[
    Fraction,
    Fraction,
    Fraction,
    list[Fraction],
    Fraction,
    Fraction,
    int,
]:
    inputs = _require_inputs(spec, "ftcs_heat")
    alpha = _bounded_fraction(inputs.get("alpha"), label="alpha", positive=True)
    dt = _bounded_fraction(inputs.get("dt"), label="dt", positive=True)
    dx = _bounded_fraction(inputs.get("dx"), label="dx", positive=True)
    raw_initial = inputs.get("interior_initial")
    if not isinstance(raw_initial, list) or not 1 <= len(raw_initial) <= _MAX_GRID_SIZE:
        raise CandidateParseError(
            f"interior_initial must contain between 1 and {_MAX_GRID_SIZE} values"
        )
    initial = [
        _bounded_fraction(value, label=f"interior_initial[{index}]")
        for index, value in enumerate(raw_initial)
    ]
    left_boundary = _bounded_fraction(
        inputs.get("left_boundary"),
        label="left_boundary",
    )
    right_boundary = _bounded_fraction(
        inputs.get("right_boundary"),
        label="right_boundary",
    )
    step_count = _bounded_int(
        inputs.get("steps"),
        minimum=0,
        maximum=_MAX_FTCS_STEPS,
        label="steps",
    )
    diffusion_number = alpha * dt / (dx * dx)
    if abs(diffusion_number) > _MAX_DIFFUSION_NUMBER:
        raise CandidateParseError("diffusion number is too large")
    return alpha, dt, dx, initial, left_boundary, right_boundary, step_count


@register_verifier
class FTCSHeatVerifier(L3SpecVerifierBase):
    verifier_id = "msc65_ftcs_heat_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        (
            alpha,
            dt,
            dx,
            initial,
            left_boundary,
            right_boundary,
            step_count,
        ) = _parse_ftcs_inputs(spec)
        diffusion_number = alpha * dt / (dx * dx)
        cfl_stable = diffusion_number <= Fraction(1, 2)
        grids: list[list[Fraction]] = [list(initial)]
        for _ in range(step_count):
            previous = grids[-1]
            updated = []
            for index, value in enumerate(previous):
                left = left_boundary if index == 0 else previous[index - 1]
                right = right_boundary if index == len(previous) - 1 else previous[index + 1]
                updated.append(value + diffusion_number * (left - 2 * value + right))
            grids.append(updated)
        grid_text = [[fraction_text(value) for value in grid] for grid in grids]
        answer = {
            "diffusion_number": fraction_text(diffusion_number),
            "cfl_stable": cfl_stable,
            "grid_evolution": grid_text,
        }
        steps = (
            step_text(
                "diffusion_cfl",
                diffusion_number=fraction_text(diffusion_number),
                cfl_stable=cfl_stable,
            ),
            step_text("ftcs_evolution", grid_evolution=grid_text),
            step_text(
                "boundary_check",
                left_boundary=fraction_text(left_boundary),
                right_boundary=fraction_text(right_boundary),
                grid_count=len(grids),
                interior_size=len(initial),
                dirichlet_fixed=True,
            ),
        )
        return answer, steps


# ---------------------------------------------------------------------------
# 68W40 combinatorial algorithms


def _parse_knapsack_inputs(
    inputs: Mapping[str, Any],
) -> tuple[int, list[list[int]]]:
    capacity = _bounded_int(
        inputs.get("capacity"),
        minimum=0,
        maximum=_MAX_KNAPSACK_CAPACITY,
        label="capacity",
    )
    raw_items = inputs.get("items")
    if not isinstance(raw_items, list) or len(raw_items) > _MAX_KNAPSACK_ITEMS:
        raise CandidateParseError(f"items must be a list of at most {_MAX_KNAPSACK_ITEMS} pairs")
    items: list[list[int]] = []
    for index, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, (list, tuple)) or len(raw_item) != 2:
            raise CandidateParseError(f"items[{index}] must be a [weight, value] pair")
        weight = _bounded_int(
            raw_item[0],
            minimum=0,
            maximum=_MAX_EXACT_PART,
            label=f"items[{index}].weight",
        )
        value = _bounded_int(
            raw_item[1],
            minimum=0,
            maximum=_MAX_EXACT_PART,
            label=f"items[{index}].value",
        )
        items.append([weight, value])
    return capacity, items


def _knapsack_dp(
    items: list[list[int]],
    capacity: int,
) -> list[list[int]]:
    dp = [[0 for _ in range(capacity + 1)] for _ in range(len(items) + 1)]
    for index, (weight, value) in enumerate(items, start=1):
        for current_capacity in range(capacity + 1):
            without_item = dp[index - 1][current_capacity]
            with_item = (
                dp[index - 1][current_capacity - weight] + value
                if weight <= current_capacity
                else -1
            )
            dp[index][current_capacity] = max(without_item, with_item)
    return dp


def _suffix_optima(
    items: list[list[int]],
    capacity: int,
) -> list[list[int]]:
    suffix = [[0 for _ in range(capacity + 1)] for _ in range(len(items) + 1)]
    for index in range(len(items) - 1, -1, -1):
        weight, value = items[index]
        for current_capacity in range(capacity + 1):
            skip = suffix[index + 1][current_capacity]
            take = (
                suffix[index + 1][current_capacity - weight] + value
                if weight <= current_capacity
                else -1
            )
            suffix[index][current_capacity] = max(skip, take)
    return suffix


def _lexicographically_smallest_optimal_subset(
    items: list[list[int]],
    capacity: int,
) -> tuple[int, list[int]]:
    suffix = _suffix_optima(items, capacity)
    optimal_value = suffix[0][capacity]
    chosen: list[int] = []
    remaining_value = optimal_value
    remaining_capacity = capacity
    start = 0
    while remaining_value:
        for index in range(start, len(items)):
            weight, value = items[index]
            if weight <= remaining_capacity and (
                value + suffix[index + 1][remaining_capacity - weight] == remaining_value
            ):
                chosen.append(index)
                remaining_capacity -= weight
                remaining_value -= value
                start = index + 1
                break
        else:
            raise CandidateParseError("optimal knapsack subset reconstruction failed")
    return optimal_value, chosen


def _huffman_solution(
    frequencies: list[int],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    nodes: list[dict[str, Any]] = [
        {
            "weight": frequency,
            "min_leaf_index": index,
            "leaves": (index,),
            "left": None,
            "right": None,
        }
        for index, frequency in enumerate(frequencies)
    ]
    merge_history: list[dict[str, int]] = []
    while len(nodes) > 1:
        nodes.sort(key=lambda node: (node["weight"], node["min_leaf_index"]))
        left = nodes.pop(0)
        right = nodes.pop(0)
        merged = {
            "weight": left["weight"] + right["weight"],
            "min_leaf_index": min(left["min_leaf_index"], right["min_leaf_index"]),
            "leaves": tuple(sorted((*left["leaves"], *right["leaves"]))),
            "left": left,
            "right": right,
        }
        merge_history.append(
            {
                "weight": merged["weight"],
                "min_leaf_index": merged["min_leaf_index"],
            }
        )
        nodes.append(merged)
    depths: dict[int, int] = {}

    def assign_depths(node: dict[str, Any], depth: int) -> None:
        if node["left"] is None and node["right"] is None:
            for leaf in node["leaves"]:
                depths[leaf] = depth
            return
        assign_depths(node["left"], depth + 1)
        assign_depths(node["right"], depth + 1)

    assign_depths(nodes[0], 0)
    code_lengths = sorted(depths[index] for index in range(len(frequencies)))
    weighted_path_length = sum(
        frequency * depths[index] for index, frequency in enumerate(frequencies)
    )
    kraft_sum = sum(
        (Fraction(1, 2**length) for length in code_lengths),
        Fraction(0),
    )
    if kraft_sum != 1:
        raise CandidateParseError("Huffman construction did not satisfy Kraft equality")
    answer = {
        "weighted_path_length": weighted_path_length,
        "code_lengths": code_lengths,
        "merge_history": merge_history,
        "kraft_sum": "1",
    }
    steps = (
        step_text("merge_history", merge_history=merge_history),
        step_text(
            "code_lengths",
            code_lengths=code_lengths,
            weighted_path_length=weighted_path_length,
            kraft_sum="1",
        ),
    )
    return answer, steps


def _parse_huffman_inputs(inputs: Mapping[str, Any]) -> list[int]:
    raw_frequencies = inputs.get("frequencies")
    if not isinstance(raw_frequencies, list) or not (
        1 <= len(raw_frequencies) <= _MAX_HUFFMAN_SYMBOLS
    ):
        raise CandidateParseError(
            f"frequencies must contain between 1 and {_MAX_HUFFMAN_SYMBOLS} values"
        )
    return [
        _bounded_int(
            frequency,
            minimum=1,
            maximum=_MAX_EXACT_PART,
            label=f"frequencies[{index}]",
        )
        for index, frequency in enumerate(raw_frequencies)
    ]


@register_verifier
class CombinatorialAlgorithmVerifier(L3SpecVerifierBase):
    verifier_id = "msc68_combinatorial_algorithm_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "combinatorial_algorithm")
        mode = inputs.get("mode")
        if mode is None:
            mode = "huffman" if "frequencies" in inputs else "knapsack"
        if mode == "knapsack":
            capacity, items = _parse_knapsack_inputs(inputs)
            dp = _knapsack_dp(items, capacity)
            optimal_value, optimal_items = _lexicographically_smallest_optimal_subset(
                items,
                capacity,
            )
            answer = {
                "optimal_value": optimal_value,
                "optimal_items": optimal_items,
            }
            steps = (
                step_text("dynamic_programming", dp_table=dp),
                step_text(
                    "optimal_subset",
                    optimal_value=optimal_value,
                    optimal_items=optimal_items,
                ),
            )
            return answer, steps
        if mode == "huffman":
            frequencies = _parse_huffman_inputs(inputs)
            return _huffman_solution(frequencies)
        raise CandidateParseError("unknown combinatorial algorithm mode")
