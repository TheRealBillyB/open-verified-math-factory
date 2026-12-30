from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_QUEUE_FIELDS = [
    "traffic_intensity",
    "steady_state",
    "blocking_probability",
    "mean_queue_length",
    "mean_wait",
    "effective_arrival_rate",
    "little_law_holds",
    "little_law_difference",
]
_FTCS_FIELDS = ["diffusion_number", "cfl_stable", "grid_evolution"]
_KNAPSACK_FIELDS = ["optimal_value", "optimal_items"]
_HUFFMAN_FIELDS = [
    "weighted_path_length",
    "code_lengths",
    "merge_history",
    "kraft_sum",
]

_QUEUE_OUTPUT = (
    "Return a JSON object with exactly the keys traffic_intensity, steady_state, "
    "blocking_probability, mean_queue_length, mean_wait, effective_arrival_rate, "
    "little_law_holds, and little_law_difference. steady_state lists the stationary "
    "probabilities pi_k in increasing k, and every rational value is written as a "
    'canonical fraction string such as "3/4". little_law_difference is '
    "L - lambda_eff*W, and little_law_holds says whether that difference is zero."
)
_FTCS_OUTPUT = (
    "Return a JSON object with exactly the keys diffusion_number, cfl_stable, and "
    "grid_evolution. diffusion_number is r = alpha*dt/dx^2, cfl_stable is true "
    "exactly when r <= 1/2, and grid_evolution lists the interior grid initially "
    "and after every time step, including all intermediate grids in order. Every "
    "rational entry is written as a canonical fraction string."
)
_KNAPSACK_OUTPUT = (
    "Return a JSON object with exactly the keys optimal_value and optimal_items. "
    "optimal_value is the largest attainable total value, and optimal_items is the "
    "lexicographically smallest sorted list of zero-based item indices attaining "
    "it; use an empty list when the empty subset is optimal."
)
_HUFFMAN_OUTPUT = (
    "Return a JSON object with exactly the keys weighted_path_length, "
    "code_lengths, merge_history, and kraft_sum. code_lengths is the sorted list of "
    "binary codeword lengths, weighted_path_length is the sum of frequency times "
    "codeword length, merge_history records the weight and smallest leaf index of "
    'each merged node in merge order, and kraft_sum is the exact string "1".'
)


def _input_value(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _random_positive_fraction(
    rng: random.Random,
    numerator_bound: int,
    denominators: tuple[int, ...] = (1, 1, 2, 3, 4),
) -> Fraction:
    return Fraction(rng.randint(1, numerator_bound), rng.choice(denominators))


def _random_fraction(rng: random.Random, bound: int) -> Fraction:
    return Fraction(
        rng.randint(-bound, bound),
        rng.choice((1, 1, 1, 2, 3, 4)),
    )


def _scaled_count(rng: random.Random, difficulty: int, start: int, span: int) -> int:
    low = start + difficulty - 1
    return rng.randint(low, low + span)


# ---------------------------------------------------------------------------
# 60K25 queueing models


def _queue_solution(
    mode: str,
    arrival: Fraction,
    service: Fraction,
    state_limit: int,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    rho = arrival / service
    if mode == "mm1":
        if rho >= 1:
            raise ValueError("an M/M/1 queue requires lambda < mu")
        steady_state = [(1 - rho) * rho**state for state in range(state_limit + 1)]
        blocking = Fraction(0)
        mean_queue_length = rho / (1 - rho)
        mean_wait = 1 / (service - arrival)
        effective_arrival = arrival
    else:
        capacity = state_limit
        if rho == 1:
            steady_state = [Fraction(1, capacity + 1) for _ in range(capacity + 1)]
        else:
            normalizer = 1 - rho ** (capacity + 1)
            steady_state = [(1 - rho) * rho**state / normalizer for state in range(capacity + 1)]
        blocking = steady_state[capacity]
        effective_arrival = arrival * (1 - blocking)
        mean_queue_length = sum(
            (state * probability for state, probability in enumerate(steady_state)),
            Fraction(0),
        )
        mean_wait = mean_queue_length / effective_arrival
    little_law_difference = mean_queue_length - effective_arrival * mean_wait
    little_law_holds = little_law_difference == 0
    answer = {
        "traffic_intensity": fraction_text(rho),
        "steady_state": [fraction_text(probability) for probability in steady_state],
        "blocking_probability": fraction_text(blocking),
        "mean_queue_length": fraction_text(mean_queue_length),
        "mean_wait": fraction_text(mean_wait),
        "effective_arrival_rate": fraction_text(effective_arrival),
        "little_law_holds": little_law_holds,
        "little_law_difference": fraction_text(little_law_difference),
    }
    steps = (
        step_text(
            "normalized_distribution",
            traffic_intensity=fraction_text(rho),
            steady_state=[fraction_text(probability) for probability in steady_state],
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
            little_law_holds=little_law_holds,
            little_law_difference=fraction_text(little_law_difference),
        ),
    )
    return answer, steps


def _queue_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    mode = rng.choice(("mm1", "mm1k"))
    arrival = _random_positive_fraction(
        rng,
        2 + 3 * difficulty,
        (1, 1, 2, 3, 4, 5),
    )
    if mode == "mm1":
        service = arrival + _random_positive_fraction(
            rng,
            1 + 2 * difficulty,
            (1, 1, 2, 3, 4, 5),
        )
        state_limit = _scaled_count(rng, difficulty, 2, 2)
        inputs = {
            "mode": mode,
            "lambda": _input_value(arrival),
            "mu": _input_value(service),
            "state_count": state_limit,
        }
        structure_key = (
            f"queueing_model:mode={mode}:lambda={fraction_text(arrival)}:"
            f"mu={fraction_text(service)}:state_count={state_limit}"
        )
    else:
        style = rng.random()
        if style < 0.30:
            service = arrival
        elif style < 0.62:
            service = arrival + _random_positive_fraction(
                rng,
                1 + 2 * difficulty,
                (1, 1, 2, 3, 4, 5),
            )
        elif style < 0.84:
            service = _random_positive_fraction(
                rng,
                2 + 3 * difficulty,
                (1, 1, 2, 3, 4, 5),
            )
            arrival = service + _random_positive_fraction(
                rng,
                1 + 2 * difficulty,
                (1, 1, 2, 3, 4, 5),
            )
        else:
            service = _random_positive_fraction(
                rng,
                2 + 3 * difficulty,
                (1, 1, 2, 3, 4, 5),
            )
        state_limit = _scaled_count(rng, difficulty, 2, 2)
        inputs = {
            "mode": mode,
            "lambda": _input_value(arrival),
            "mu": _input_value(service),
            "capacity": state_limit,
        }
        structure_key = (
            f"queueing_model:mode={mode}:lambda={fraction_text(arrival)}:"
            f"mu={fraction_text(service)}:capacity={state_limit}"
        )
    answer, steps = _queue_solution(mode, arrival, service, state_limit)
    spec = {
        "spec_version": 1,
        "task_type": "queueing_model",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_QUEUE_FIELDS)},
    }
    return spec, json_answer(answer), steps, structure_key


def _queue_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    arrival = values["lambda"]
    service = values["mu"]
    if values["mode"] == "mm1":
        state_limit = values["state_count"]
        return (
            f"Consider a stable M/M/1 queue with Poisson arrival rate lambda = {arrival} "
            f"and exponential service rate mu = {service}. The traffic intensity is "
            f"rho = lambda/mu, and the stationary probability of k customers in the "
            f"system is pi_k = (1-rho) rho^k. Report the distribution for "
            f"k = 0, 1, ..., {state_limit}. For this model the mean number in the "
            f"system is L = rho/(1-rho), the mean time in the system is "
            f"W = 1/(mu-lambda), and no arrivals are blocked. {_QUEUE_OUTPUT}"
        )
    capacity = values["capacity"]
    return (
        f"Consider an M/M/1/K queue with Poisson arrival rate lambda = {arrival}, "
        f"exponential service rate mu = {service}, and finite capacity K = {capacity}. "
        f"At most K customers can be in the system; an arrival that finds the system "
        f"full is blocked and lost. With rho = lambda/mu, the stationary distribution "
        f"is pi_k = (1-rho) rho^k/(1-rho^(K+1)) for k = 0, ..., K when rho is not 1, "
        f"and pi_k = 1/(K+1) when rho = 1. The blocking probability is pi_K, the "
        f"effective arrival rate is lambda_eff = lambda (1-pi_K), the mean number in "
        f"the system is L = sum over k = 0, 1, ..., K of k pi_k, and W = "
        f"L/lambda_eff. {_QUEUE_OUTPUT}"
    )


def _queue_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    arrival = values["lambda"]
    service = values["mu"]
    if values["mode"] == "mm1":
        state_limit = values["state_count"]
        return (
            f"A help desk has one server. Requests arrive as a Poisson process at rate "
            f"lambda = {arrival} per hour, and service times are exponential with rate "
            f"mu = {service} per hour. In steady state the probability of k requests in "
            f"the system is pi_k = (1-rho) rho^k, where rho = lambda/mu. Report the "
            f"probabilities for k = 0 through {state_limit}, together with the mean "
            f"number in the system L = rho/(1-rho), the mean time in the system "
            f"W = 1/(mu-lambda), and the fact that no requests are blocked. "
            f"{_QUEUE_OUTPUT}"
        )
    capacity = values["capacity"]
    return (
        f"A small clinic has one examination room and space for at most K = {capacity} "
        f"patients in the system, including the patient being served. Patients arrive "
        f"at Poisson rate lambda = {arrival} per hour and are served at exponential "
        f"rate mu = {service} per hour; a patient who arrives when the system is full "
        f"is turned away. Writing rho = lambda/mu, the stationary probabilities are "
        f"pi_k = (1-rho) rho^k/(1-rho^(K+1)) for k = 0, ..., K when rho is not 1, "
        f"and pi_k = 1/(K+1) when rho = 1. The turned-away probability is pi_K, the "
        f"effective arrival rate is lambda_eff = lambda (1-pi_K), the mean number in "
        f"the system is L = sum over k = 0, 1, ..., K of k pi_k, and W = "
        f"L/lambda_eff. {_QUEUE_OUTPUT}"
    )


# ---------------------------------------------------------------------------
# 65M06 FTCS heat scheme


def _ftcs_solution(
    alpha: Fraction,
    dt: Fraction,
    dx: Fraction,
    initial: list[Fraction],
    left_boundary: Fraction,
    right_boundary: Fraction,
    step_count: int,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    diffusion_number = alpha * dt / (dx * dx)
    cfl_stable = diffusion_number <= Fraction(1, 2)
    grids: list[list[Fraction]] = [list(initial)]
    current = list(initial)
    for _ in range(step_count):
        updated: list[Fraction] = []
        for index, value in enumerate(current):
            left = left_boundary if index == 0 else current[index - 1]
            right = right_boundary if index == len(current) - 1 else current[index + 1]
            updated.append(value + diffusion_number * (left - 2 * value + right))
        grids.append(updated)
        current = updated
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


def _ftcs_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    interior_size = _scaled_count(rng, difficulty, 2, 2)
    step_count = _scaled_count(rng, difficulty, 1, 2)
    dx = _random_positive_fraction(rng, 2 + difficulty, (1, 1, 2, 3))
    alpha = _random_positive_fraction(rng, 2 + difficulty, (1, 1, 2, 3))
    stable = rng.random() < 0.5
    if stable:
        target_r = rng.choice(
            (
                Fraction(1, 6),
                Fraction(1, 5),
                Fraction(1, 4),
                Fraction(1, 3),
                Fraction(3, 8),
                Fraction(2, 5),
                Fraction(1, 2),
            )
        )
    else:
        target_r = rng.choice(
            (
                Fraction(3, 5),
                Fraction(2, 3),
                Fraction(3, 4),
                Fraction(1),
                Fraction(5, 4),
                Fraction(3, 2),
                Fraction(2),
            )
        )
    dt = target_r * dx * dx / alpha
    initial = [_random_fraction(rng, 2 + difficulty) for _ in range(interior_size)]
    if not any(initial):
        initial[rng.randrange(interior_size)] = Fraction(1)
    left_boundary = _random_fraction(rng, 2 + difficulty)
    right_boundary = _random_fraction(rng, 2 + difficulty)
    answer, steps = _ftcs_solution(
        alpha,
        dt,
        dx,
        initial,
        left_boundary,
        right_boundary,
        step_count,
    )
    inputs = {
        "alpha": _input_value(alpha),
        "dt": _input_value(dt),
        "dx": _input_value(dx),
        "interior_initial": [_input_value(value) for value in initial],
        "left_boundary": _input_value(left_boundary),
        "right_boundary": _input_value(right_boundary),
        "steps": step_count,
    }
    spec = {
        "spec_version": 1,
        "task_type": "ftcs_heat",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_FTCS_FIELDS)},
    }
    structure_key = (
        f"ftcs_heat:alpha={fraction_text(alpha)}:dt={fraction_text(dt)}:"
        f"dx={fraction_text(dx)}:initial={json_answer(inputs['interior_initial'])}:"
        f"left={fraction_text(left_boundary)}:right={fraction_text(right_boundary)}:"
        f"steps={step_count}"
    )
    return spec, json_answer(answer), steps, structure_key


def _grid_text(values: list[int | str]) -> str:
    return "[" + ", ".join(str(value) for value in values) + "]"


def _ftcs_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        f"Consider the one-dimensional heat equation u_t = alpha u_xx discretized by "
        f"the forward-time centered-space (FTCS) scheme with thermal diffusivity "
        f"alpha = {values['alpha']}, time step dt = {values['dt']}, and uniform grid "
        f"spacing dx = {values['dx']}. The diffusion number is r = alpha*dt/dx^2, and "
        f"each interior value is updated by u_i' = u_i + r (u_(i-1) - 2 u_i + u_(i+1)). "
        f"The fixed Dirichlet boundary values are u_0 = {values['left_boundary']} and "
        f"u_(n+1) = {values['right_boundary']}. The initial interior grid "
        f"[u_1, ..., u_n] is {_grid_text(values['interior_initial'])}. Advance the "
        f"scheme for {values['steps']} time steps, keeping the boundary values fixed. "
        f"The scheme is CFL-stable when r <= 1/2; even if r > 1/2, perform the same "
        f"exact update at every step. {_FTCS_OUTPUT}"
    )


def _ftcs_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        f"A thin metal rod is heated along its length. Its thermal diffusivity is "
        f"alpha = {values['alpha']}, the time increment is dt = {values['dt']}, and "
        f"temperature sensors are equally spaced by dx = {values['dx']}. Between the "
        f"two ends, the temperature update at sensor i is u_i' = u_i + r "
        f"(u_(i-1) - 2 u_i + u_(i+1)), where r = alpha*dt/dx^2. The left end is held "
        f"at {values['left_boundary']} and the right end is held at "
        f"{values['right_boundary']} for the whole experiment. The initial interior "
        f"temperature readings [u_1, ..., u_n] are "
        f"{_grid_text(values['interior_initial'])}. Simulate {values['steps']} time "
        f"steps with these fixed end temperatures. Report whether the diffusion "
        f"number satisfies the CFL stability condition r <= 1/2 and, whether stable "
        f"or not, the exact interior temperature grid after each step. {_FTCS_OUTPUT}"
    )


# ---------------------------------------------------------------------------
# 68W40 combinatorial algorithms


def _knapsack_dp(
    weights: list[int],
    values: list[int],
    capacity: int,
) -> list[list[int]]:
    dp = [[0 for _ in range(capacity + 1)] for _ in range(len(weights) + 1)]
    for index, (weight, value) in enumerate(zip(weights, values, strict=True), start=1):
        for current_capacity in range(capacity + 1):
            best = dp[index - 1][current_capacity]
            if weight <= current_capacity:
                best = max(best, dp[index - 1][current_capacity - weight] + value)
            dp[index][current_capacity] = best
    return dp


def _suffix_best(
    weights: list[int],
    values: list[int],
    capacity: int,
) -> list[list[int]]:
    best = [[0 for _ in range(capacity + 1)] for _ in range(len(weights) + 1)]
    for index in range(len(weights) - 1, -1, -1):
        weight = weights[index]
        value = values[index]
        for current_capacity in range(capacity + 1):
            skip = best[index + 1][current_capacity]
            take = (
                best[index + 1][current_capacity - weight] + value
                if weight <= current_capacity
                else -1
            )
            best[index][current_capacity] = max(skip, take)
    return best


def _knapsack_solution(
    capacity: int,
    items: list[list[int]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    weights = [item[0] for item in items]
    values = [item[1] for item in items]
    dp = _knapsack_dp(weights, values, capacity)
    optimal_value = dp[len(items)][capacity]
    suffix = _suffix_best(weights, values, capacity)
    optimal_items: list[int] = []
    remaining_value = optimal_value
    remaining_capacity = capacity
    start = 0
    while remaining_value > 0:
        for index in range(start, len(items)):
            weight = weights[index]
            value = values[index]
            if weight > remaining_capacity:
                continue
            if value + suffix[index + 1][remaining_capacity - weight] == remaining_value:
                optimal_items.append(index)
                remaining_capacity -= weight
                remaining_value -= value
                start = index + 1
                break
        else:
            raise RuntimeError("failed to reconstruct an optimal knapsack subset")
    answer = {"optimal_value": optimal_value, "optimal_items": optimal_items}
    steps = (
        step_text("dynamic_programming", dp_table=dp),
        step_text(
            "optimal_subset",
            optimal_value=optimal_value,
            optimal_items=optimal_items,
        ),
    )
    return answer, steps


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
    root = nodes[0]
    depths: dict[int, int] = {}

    def visit(node: dict[str, Any], depth: int) -> None:
        if node["left"] is None and node["right"] is None:
            for leaf in node["leaves"]:
                depths[leaf] = depth
            return
        visit(node["left"], depth + 1)
        visit(node["right"], depth + 1)

    visit(root, 0)
    code_lengths = sorted(depths[index] for index in range(len(frequencies)))
    weighted_path_length = sum(
        frequency * depths[index] for index, frequency in enumerate(frequencies)
    )
    kraft_sum = sum(
        (Fraction(1, 2**length) for length in code_lengths),
        Fraction(0),
    )
    if kraft_sum != 1:
        raise RuntimeError("Huffman code failed the Kraft equality")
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


def _combinatorial_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    mode = rng.choice(("knapsack", "huffman"))
    if mode == "knapsack":
        item_count = _scaled_count(rng, difficulty, 2, 2)
        capacity = rng.randint(4 + 3 * (difficulty - 1), 8 + 3 * (difficulty - 1))
        max_weight = 3 + 2 * difficulty
        max_value = 4 + 3 * difficulty
        items: list[list[int]] = []
        for _ in range(item_count):
            weight = rng.randint(1, max_weight)
            if rng.random() < 0.08:
                weight = 0
            value = rng.randint(0, max_value)
            items.append([weight, value])
        answer, steps = _knapsack_solution(capacity, items)
        inputs = {"mode": mode, "capacity": capacity, "items": items}
        spec = {
            "spec_version": 1,
            "task_type": "combinatorial_algorithm",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_KNAPSACK_FIELDS),
            },
        }
        structure_key = (
            f"combinatorial_algorithm:mode=knapsack:capacity={capacity}:items={json_answer(items)}"
        )
        return spec, json_answer(answer), steps, structure_key
    frequency_count = _scaled_count(rng, difficulty, 3, 2)
    max_frequency = 3 + 2 * difficulty
    style = rng.randrange(4)
    if style == 0:
        frequencies = [rng.randint(1, 3) for _ in range(frequency_count)]
    elif style == 1:
        frequencies = [rng.randint(1, max_frequency) for _ in range(frequency_count)]
    elif style == 2:
        frequencies = [
            1 + (index * rng.randint(1, max_frequency)) for index in range(frequency_count)
        ]
    else:
        frequencies = [rng.randint(1, max(2, max_frequency // 2)) for _ in range(frequency_count)]
    answer, steps = _huffman_solution(frequencies)
    inputs = {"mode": mode, "frequencies": frequencies}
    spec = {
        "spec_version": 1,
        "task_type": "combinatorial_algorithm",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_HUFFMAN_FIELDS),
        },
    }
    structure_key = f"combinatorial_algorithm:mode=huffman:frequencies={json_answer(frequencies)}"
    return spec, json_answer(answer), steps, structure_key


def _combinatorial_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    if values["mode"] == "knapsack":
        items = values["items"]
        item_lines = ", ".join(
            f"item {index}: (weight {weight}, value {value})"
            for index, (weight, value) in enumerate(items)
        )
        return (
            f"Consider the 0-1 knapsack problem with capacity C = {values['capacity']}. "
            f"There are {len(items)} items, indexed from 0, and each item may be chosen "
            f"at most once. The item data are {item_lines}. Choose a subset of items "
            f"whose total weight is at most C and whose total value is as large as "
            f"possible. Break ties by taking the lexicographically smallest sorted "
            f"index list. {_KNAPSACK_OUTPUT}"
        )
    frequencies = values["frequencies"]
    return (
        f"Consider a binary prefix code for {len(frequencies)} symbols whose positive "
        f"integer frequencies are {frequencies}, where symbol i has frequency "
        f"frequencies[i]. Build a Huffman code by repeatedly merging the two nodes of "
        f"smallest weight, breaking equal-weight ties by the smallest leaf index in "
        f"the node. Every merge produces a node whose weight is the sum of its two "
        f"children. Determine the resulting codeword lengths, the weighted path "
        f"length, and the exact Kraft sum. {_HUFFMAN_OUTPUT}"
    )


def _combinatorial_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    if values["mode"] == "knapsack":
        items = values["items"]
        item_lines = ", ".join(
            f"parcel {index} weighs {weight} kg and is worth {value} points"
            for index, (weight, value) in enumerate(items)
        )
        return (
            f"A courier is loading parcels into a vehicle that can carry at most "
            f"{values['capacity']} kg. The available parcels are indexed from 0: "
            f"{item_lines}. Each parcel may be taken at most once, and the courier "
            f"wants the greatest possible total value without exceeding the weight "
            f"limit. If several subsets give the same best value, report the "
            f"lexicographically smallest sorted list of parcel indices. "
            f"{_KNAPSACK_OUTPUT}"
        )
    frequencies = values["frequencies"]
    return (
        f"A telemetry alphabet contains {len(frequencies)} distinct symbols. In a "
        f"sample of transmissions, symbol i occurs frequencies[i] times, with the "
        f"frequency list {frequencies}. A binary Huffman code is formed by repeatedly "
        f"joining the two least frequent nodes, using the smallest leaf index to "
        f"break ties between equal-weight nodes. Each join creates a node whose "
        f"frequency is the sum of its children. Determine the sorted codeword "
        f"lengths, the total frequency-weighted codeword length, the merge history, "
        f"and the exact Kraft sum. {_HUFFMAN_OUTPUT}"
    )


@register_generator
class QueueingModelGenerator(L3SpecGenerator):
    generator_id = "msc60_queueing_model_v1"
    verifier_id = "msc60_queueing_model_verifier_v1"
    msc_codes = ("60K25",)
    msc_primary = "60"
    branch_name = "queueing_models"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc60_queueing_model_family"
    seed_scope = "msc60_queueing_model_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _queue_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _queue_symbolic(spec)


@register_generator
class QueueingModelWordProblemGenerator(QueueingModelGenerator):
    generator_id = "msc60_queueing_model_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _queue_word(spec)


@register_generator
class FTCSHeatGenerator(L3SpecGenerator):
    generator_id = "msc65_ftcs_heat_v1"
    verifier_id = "msc65_ftcs_heat_verifier_v1"
    msc_codes = ("65M06",)
    msc_primary = "65"
    branch_name = "ftcs_heat"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc65_ftcs_heat_family"
    seed_scope = "msc65_ftcs_heat_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _ftcs_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _ftcs_symbolic(spec)


@register_generator
class FTCSHeatWordProblemGenerator(FTCSHeatGenerator):
    generator_id = "msc65_ftcs_heat_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _ftcs_word(spec)


@register_generator
class CombinatorialAlgorithmGenerator(L3SpecGenerator):
    generator_id = "msc68_combinatorial_algorithm_v1"
    verifier_id = "msc68_combinatorial_algorithm_verifier_v1"
    msc_codes = ("68W40",)
    msc_primary = "68"
    branch_name = "combinatorial_algorithms"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc68_combinatorial_algorithm_family"
    seed_scope = "msc68_combinatorial_algorithm_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _combinatorial_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _combinatorial_symbolic(spec)


@register_generator
class CombinatorialAlgorithmWordProblemGenerator(CombinatorialAlgorithmGenerator):
    generator_id = "msc68_combinatorial_algorithm_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _combinatorial_word(spec)
