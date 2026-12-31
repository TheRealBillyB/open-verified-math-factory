from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_AFFINE_FIELDS = [
    "composition",
    "inverse",
    "multiplicative_order",
    "action_on_points",
]
_MEASURE_FIELDS = [
    "invariance_checks",
    "orbit",
    "space_average",
    "time_average",
    "birkhoff_difference",
    "birkhoff_holds",
]
_DELAY_FIELDS = [
    "interval_0",
    "interval_1",
    "continuity_at_0",
    "continuity_at_tau",
    "residual_0",
    "residual_1",
    "evaluations",
]

_AFFINE_OUTPUT = (
    "Return a JSON object with exactly the keys composition, inverse, "
    "multiplicative_order, and action_on_points. composition and inverse are the "
    "pairs [A,B] for the affine maps x -> A*x+B on the cyclic state space. "
    "multiplicative_order is the least positive order of T(a,b) in the affine "
    "group, and action_on_points lists T(a,b)(x) for the supplied points in "
    "their stated order."
)

_MEASURE_OUTPUT = (
    "Return a JSON object with exactly the keys invariance_checks, orbit, "
    "space_average, time_average, birkhoff_difference, and birkhoff_holds. "
    "invariance_checks has one entry per event, in event order. Each entry has "
    "the zero-based event index, the sorted index list preimage under T, the "
    "normalized measures of the event and its preimage as canonical rational "
    "strings, and a boolean holds. orbit contains the state labels from time 0 "
    "through the requested final time. space_average is the normalized measure "
    "of the selected time event. time_average averages its indicator over all "
    "those orbit times. birkhoff_difference is time_average minus "
    "space_average, and birkhoff_holds says whether that difference is zero."
)

_DELAY_OUTPUT = (
    "Return a JSON object with exactly the keys interval_0, interval_1, "
    "continuity_at_0, continuity_at_tau, residual_0, residual_1, and evaluations. "
    "Encode every polynomial as a list of [coefficient, [power]] terms with "
    "canonical rational-string coefficients, increasing powers, and zero terms "
    "omitted. interval_0 uses t on [0,tau], while interval_1 uses s = t-tau on "
    "[tau,2*tau]. continuity_at_0 is y(0)-phi(0), and continuity_at_tau is the "
    "difference between the second-interval constant term and the first-interval "
    "value at tau. residual_0 encodes y' - a*phi(t-tau) - f(t), and residual_1 "
    "encodes its local second-interval analogue; both are empty for an exact "
    "solution. evaluations contains the exact solution values at the requested "
    "times in their stated order. All continuity values, residuals, and "
    "evaluations use canonical rational strings."
)


def _fraction_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _trim(coefficients: list[Fraction]) -> list[Fraction]:
    result = list(coefficients) or [Fraction(0)]
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _poly_add(*polynomials: list[Fraction]) -> list[Fraction]:
    size = max((len(polynomial) for polynomial in polynomials), default=1)
    result = [Fraction(0) for _ in range(size)]
    for polynomial in polynomials:
        for power, coefficient in enumerate(polynomial):
            result[power] += coefficient
    return _trim(result)


def _poly_scale(polynomial: list[Fraction], scale: Fraction) -> list[Fraction]:
    return _trim([coefficient * scale for coefficient in polynomial])


def _poly_shift(polynomial: list[Fraction], shift: Fraction) -> list[Fraction]:
    """Return p(t + shift) for an ascending coefficient list p."""

    result = [Fraction(0) for _ in range(max(1, len(polynomial)))]
    for power, coefficient in enumerate(polynomial):
        if not coefficient:
            continue
        for local_power in range(power + 1):
            result[local_power] += (
                coefficient * math.comb(power, local_power) * shift ** (power - local_power)
            )
    return _trim(result)


def _poly_derivative(polynomial: list[Fraction]) -> list[Fraction]:
    if len(polynomial) <= 1:
        return [Fraction(0)]
    return _trim(
        [power * polynomial[power] for power in range(1, len(polynomial))],
    )


def _poly_integral(derivative: list[Fraction], initial: Fraction) -> list[Fraction]:
    result = [Fraction(0) for _ in range(len(derivative) + 1)]
    result[0] = initial
    for power, coefficient in enumerate(derivative):
        result[power + 1] = coefficient / (power + 1)
    return _trim(result)


def _poly_evaluate(polynomial: list[Fraction], point: Fraction) -> Fraction:
    value = Fraction(0)
    for coefficient in reversed(polynomial):
        value = value * point + coefficient
    return value


def _terms_json(polynomial: list[Fraction]) -> list[list[object]]:
    return [
        [fraction_text(coefficient), [power]]
        for power, coefficient in enumerate(_trim(polynomial))
        if coefficient
    ]


def _term_text(coefficient: Fraction, power: int, variable: str) -> str:
    magnitude = abs(coefficient)
    magnitude_text = fraction_text(magnitude)
    if power == 0:
        return magnitude_text
    body = variable if power == 1 else f"{variable}**{power}"
    if magnitude == 1:
        return body
    return f"{magnitude_text}*{body}"


def _polynomial_text(polynomial: list[Fraction], variable: str) -> str:
    rendered: list[str] = []
    for power, coefficient in enumerate(polynomial):
        if not coefficient:
            continue
        body = _term_text(coefficient, power, variable)
        rendered.append(body if coefficient > 0 else f"-{body}")
    if not rendered:
        return "0"
    result = rendered[0]
    for term in rendered[1:]:
        if term.startswith("-"):
            result += f" - {term[1:]}"
        else:
            result += f" + {term}"
    return result


def _exact_fraction(value: int | str) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("boolean is not an exact rational")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    raise ValueError("expected an exact rational")


def _affine_order(n: int, a: int, b: int) -> int:
    current_a, current_b = 1 % n, 0
    for order in range(1, n * n + 1):
        current_a, current_b = (a * current_a) % n, (a * current_b + b) % n
        if current_a == 1 % n and current_b == 0:
            return order
    raise RuntimeError("affine element did not reach the identity within the group bound")


def _affine_answer(inputs: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    n = inputs["n"]
    a = inputs["a"]
    b = inputs["b"]
    c = inputs["c"]
    d = inputs["d"]
    points = inputs["points"]
    composition = [(a * c) % n, (a * d + b) % n]
    inverse_a = pow(a, -1, n)
    inverse = [inverse_a, (-inverse_a * b) % n]
    order = _affine_order(n, a, b)
    actions = [(a * point + b) % n for point in points]
    answer = {
        "composition": composition,
        "inverse": inverse,
        "multiplicative_order": order,
        "action_on_points": actions,
    }
    steps = (
        step_text("affine_composition", composition=composition),
        step_text("affine_inverse", inverse=inverse),
        step_text(
            "multiplicative_order",
            multiplicative_order=order,
            action_on_points=actions,
        ),
    )
    return answer, steps


def _units_modulo(n: int) -> list[int]:
    return [value for value in range(1, n) if math.gcd(value, n) == 1]


def _affine_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    n = rng.randint(2 * difficulty + 2, 5 * difficulty + 3)
    units = _units_modulo(n)
    a = rng.choice(units)
    c = rng.choice(units)
    b = rng.randrange(n)
    d = rng.randrange(n)
    point_count = 1 + difficulty // 3
    points = sorted(rng.sample(range(n), point_count))
    inputs = {"n": n, "a": a, "b": b, "c": c, "d": d, "points": points}
    spec = {
        "spec_version": 1,
        "task_type": "affine_group",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_AFFINE_FIELDS)},
    }
    answer, steps = _affine_answer(inputs)
    structure_key = f"affine_group:n={n}:a={a}:b={b}:c={c}:d={d}:points={tuple(points)}"
    return spec, json_answer(answer), steps, structure_key


def _cycles_of(permutation: list[int]) -> list[list[int]]:
    seen = [False] * len(permutation)
    cycles: list[list[int]] = []
    for start in range(len(permutation)):
        if seen[start]:
            continue
        cycle: list[int] = []
        current = start
        while not seen[current]:
            seen[current] = True
            cycle.append(current)
            current = permutation[current]
        cycles.append(cycle)
    return cycles


def _measure_answer(inputs: dict[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    states = inputs["states"]
    weights = inputs["weights"]
    permutation = inputs["T"]
    events = inputs["events"]
    start = inputs["start"]
    orbit_steps = inputs["orbit_steps"]
    time_event = inputs["time_event"]
    total_weight = sum(weights)

    invariance_checks: list[dict[str, Any]] = []
    event_measures: list[Fraction] = []
    for event_index, event in enumerate(events):
        event_set = set(event)
        preimage = [
            state_index for state_index, image in enumerate(permutation) if image in event_set
        ]
        measure_event = Fraction(sum(weights[index] for index in event), total_weight)
        measure_preimage = Fraction(
            sum(weights[index] for index in preimage),
            total_weight,
        )
        event_measures.append(measure_event)
        invariance_checks.append(
            {
                "event": event_index,
                "preimage": preimage,
                "measure_event": fraction_text(measure_event),
                "measure_preimage": fraction_text(measure_preimage),
                "holds": measure_event == measure_preimage,
            },
        )

    orbit_indices = [start]
    for _ in range(orbit_steps):
        orbit_indices.append(permutation[orbit_indices[-1]])
    orbit = [states[index] for index in orbit_indices]
    selected_event = set(events[time_event])
    hits = sum(1 for index in orbit_indices if index in selected_event)
    time_average = Fraction(hits, len(orbit_indices))
    space_average = event_measures[time_event]
    difference = time_average - space_average
    holds = difference == 0
    answer = {
        "invariance_checks": invariance_checks,
        "orbit": orbit,
        "space_average": fraction_text(space_average),
        "time_average": fraction_text(time_average),
        "birkhoff_difference": fraction_text(difference),
        "birkhoff_holds": holds,
    }
    steps = (
        step_text(
            "preimage_measure_invariance",
            invariance_checks=invariance_checks,
        ),
        step_text(
            "orbit_time_average",
            orbit=orbit,
            time_average=fraction_text(time_average),
        ),
        step_text(
            "space_average_comparison",
            space_average=fraction_text(space_average),
            birkhoff_difference=fraction_text(difference),
            birkhoff_holds=holds,
        ),
    )
    return answer, steps


def _measure_permutation(
    rng: random.Random,
    n: int,
    full_cycle: bool,
) -> list[int]:
    if full_cycle:
        order = list(range(n))
        rng.shuffle(order)
        permutation = [0] * n
        for index, state in enumerate(order):
            permutation[state] = order[(index + 1) % n]
        return permutation
    permutation = list(range(n))
    rng.shuffle(permutation)
    if all(value == index for index, value in enumerate(permutation)):
        permutation[0], permutation[1] = permutation[1], permutation[0]
    return permutation


def _measure_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    state_count = 3 + difficulty
    states = [f"s{index}" for index in range(state_count)]
    full_cycle = rng.random() < 0.5
    permutation = _measure_permutation(rng, state_count, full_cycle)
    cycles = _cycles_of(permutation)
    weight_bound = 2 + difficulty
    cycle_weights = [rng.randint(1, weight_bound) for _ in cycles]
    weights = [0] * state_count
    for cycle, weight in zip(cycles, cycle_weights, strict=True):
        for index in cycle:
            weights[index] = weight

    periodic = rng.random() < 0.5
    eligible_cycles = [cycle for cycle in cycles if len(cycle) > 1]
    if not periodic and not eligible_cycles:
        periodic = True
    if periodic:
        chosen_cycle = rng.choice(cycles)
        orbit_steps = len(chosen_cycle) * rng.randint(1, 1 + difficulty // 4)
    else:
        chosen_cycle = rng.choice(eligible_cycles)
        orbit_steps = rng.randint(0, len(chosen_cycle) - 1)
    orbit_steps = max(orbit_steps, max(2, difficulty // 2))
    start = rng.choice(chosen_cycle)

    event_count = 1 + difficulty // 3
    proper_subsets = [
        tuple(index for index in range(state_count) if mask >> index & 1)
        for mask in range(1, (1 << state_count) - 1)
    ]
    rng.shuffle(proper_subsets)
    events = [list(event) for event in proper_subsets[:event_count]]
    time_event = rng.randrange(event_count)

    inputs = {
        "states": states,
        "weights": weights,
        "T": permutation,
        "events": events,
        "start": start,
        "orbit_steps": orbit_steps,
        "time_event": time_event,
    }
    spec = {
        "spec_version": 1,
        "task_type": "measure_preserving_map",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_MEASURE_FIELDS)},
    }
    answer, steps = _measure_answer(inputs)
    structure_key = f"measure_preserving_map:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _delay_solution(
    inputs: dict[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...], list[Fraction], list[Fraction]]:
    tau = _exact_fraction(inputs["tau"])
    a_value = _exact_fraction(inputs["a"])
    phi = _trim([_exact_fraction(value) for value in inputs["phi"]])
    forcing = _trim([_exact_fraction(value) for value in inputs["f"]])
    first_derivative = _poly_add(
        _poly_scale(_poly_shift(phi, -tau), a_value),
        forcing,
    )
    interval_0 = _poly_integral(first_derivative, phi[0] if phi else Fraction(0))
    second_forcing = _poly_shift(forcing, tau)
    second_derivative = _poly_add(_poly_scale(interval_0, a_value), second_forcing)
    interval_1 = _poly_integral(
        second_derivative,
        _poly_evaluate(interval_0, tau),
    )

    continuity_0 = _poly_evaluate(interval_0, Fraction(0)) - _poly_evaluate(
        phi,
        Fraction(0),
    )
    continuity_tau = _poly_evaluate(interval_1, Fraction(0)) - _poly_evaluate(
        interval_0,
        tau,
    )
    residual_0 = _trim(
        _poly_add(
            _poly_derivative(interval_0),
            _poly_scale(_poly_shift(phi, -tau), -a_value),
            _poly_scale(forcing, Fraction(-1)),
        ),
    )
    residual_1 = _trim(
        _poly_add(
            _poly_derivative(interval_1),
            _poly_scale(interval_0, -a_value),
            _poly_scale(second_forcing, Fraction(-1)),
        ),
    )

    evaluations: list[str] = []
    for raw_time in inputs["evaluation_points"]:
        time_value = _exact_fraction(raw_time)
        if time_value < 0:
            value = _poly_evaluate(phi, time_value)
        elif time_value <= tau:
            value = _poly_evaluate(interval_0, time_value)
        else:
            value = _poly_evaluate(interval_1, time_value - tau)
        evaluations.append(fraction_text(value))

    answer = {
        "interval_0": _terms_json(interval_0),
        "interval_1": _terms_json(interval_1),
        "continuity_at_0": fraction_text(continuity_0),
        "continuity_at_tau": fraction_text(continuity_tau),
        "residual_0": _terms_json(residual_0),
        "residual_1": _terms_json(residual_1),
        "evaluations": evaluations,
    }
    steps = (
        step_text("first_interval", interval_0=answer["interval_0"]),
        step_text("second_interval", interval_1=answer["interval_1"]),
        step_text(
            "continuity_residual_checks",
            continuity_at_0=answer["continuity_at_0"],
            continuity_at_tau=answer["continuity_at_tau"],
            residual_0=answer["residual_0"],
            residual_1=answer["residual_1"],
            evaluations=evaluations,
        ),
    )
    return answer, steps, interval_0, interval_1


def _random_coefficients(
    rng: random.Random,
    degree: int,
    bound: int,
    denominator: int,
) -> list[Fraction]:
    coefficients = [
        Fraction(rng.randint(-bound, bound), rng.randint(1, denominator)) for _ in range(degree + 1)
    ]
    if coefficients[-1] == 0:
        coefficients[-1] = Fraction(rng.choice((-1, 1)))
    return coefficients


def _delay_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    if difficulty <= 2:
        tau = Fraction(rng.randint(1, 2))
        a_value = Fraction(rng.choice((-2, -1, 1, 2)))
        coefficient_denominator = 1
    else:
        tau_denominator = rng.randint(1, 1 + difficulty // 4)
        tau = Fraction(rng.randint(1, 2 * tau_denominator + 1), tau_denominator)
        a_denominator = rng.randint(1, 1 + difficulty // 4)
        a_numerator = rng.randint(1, 1 + difficulty // 2)
        a_value = Fraction(a_numerator * rng.choice((-1, 1)), a_denominator)
        coefficient_denominator = rng.randint(1, 1 + difficulty // 4)

    phi_degree = 1 + difficulty // 3
    forcing_degree = difficulty // 4
    phi = _random_coefficients(
        rng,
        phi_degree,
        1 + difficulty // 3,
        coefficient_denominator,
    )
    forcing = _random_coefficients(
        rng,
        forcing_degree,
        2 + difficulty // 2,
        coefficient_denominator,
    )
    if not any(forcing):
        forcing[0] = Fraction(1)

    candidate_times = [
        -tau,
        -tau / 2,
        Fraction(0),
        tau / 2,
        tau,
        Fraction(3, 2) * tau,
        2 * tau,
    ]
    evaluation_count = 2 + difficulty // 4
    selected_times = [
        rng.choice((-tau, -tau / 2, Fraction(0))),
        rng.choice((tau, Fraction(3, 2) * tau, 2 * tau)),
    ]
    rng.shuffle(candidate_times)
    for candidate in candidate_times:
        if len(selected_times) >= evaluation_count:
            break
        if candidate not in selected_times:
            selected_times.append(candidate)
    while len(selected_times) < evaluation_count:
        selected_times.append(rng.choice(candidate_times))
    rng.shuffle(selected_times)

    inputs: dict[str, Any] = {
        "tau": _fraction_input(tau),
        "a": _fraction_input(a_value),
        "phi": [_fraction_input(value) for value in phi],
        "f": [_fraction_input(value) for value in forcing],
        "evaluation_points": [_fraction_input(value) for value in selected_times],
    }
    answer, _steps, interval_0, interval_1 = _delay_solution(inputs)
    degree_bound = max(len(interval_0), len(interval_1)) - 1
    inputs["degree_bound"] = degree_bound
    answer, steps = _delay_solution(inputs)[:2]

    spec = {
        "spec_version": 1,
        "task_type": "delay_differential_equation",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_DELAY_FIELDS)},
    }
    structure_key = f"delay_differential_equation:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


class _AffineMeasureDelayGenerator(L3SpecGenerator):
    """Shared constructor for the three independent depth-6 families."""


@register_generator
class AffineGroupGenerator(_AffineMeasureDelayGenerator):
    generator_id = "msc20_affine_group_v1"
    verifier_id = "msc20_affine_group_verifier_v1"
    msc_codes = ("20E22",)
    msc_primary = "20"
    branch_name = "affine_group_actions"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc20_affine_group_family"
    seed_scope = "msc20_affine_group_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _affine_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"On the cyclic group Z/{values['n']}Z, consider the affine maps "
            f"T(a,b)(x) = a*x+b and T(c,d)(x) = c*x+d, where a = {values['a']}, "
            f"b = {values['b']}, c = {values['c']}, d = {values['d']}, and all "
            f"values are reduced modulo {values['n']}. Determine the composition "
            "T(a,b) after T(c,d), the inverse of T(a,b), the least positive "
            "multiplicative order of T(a,b), and the images under T(a,b) of the "
            f"points {values['points']} in the listed order. {_AFFINE_OUTPUT}"
        )


@register_generator
class AffineGroupWordProblemGenerator(AffineGroupGenerator):
    generator_id = "msc20_affine_group_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"A cyclic device has {values['n']} positions labelled 0 through "
            f"{values['n'] - 1}. One operation sends position x to "
            f"{values['a']}*x+{values['b']} modulo {values['n']}, and a second "
            f"sends x to {values['c']}*x+{values['d']} modulo {values['n']}. "
            "Find the single operation equivalent to applying the second "
            "operation and then the first, the reverse operation for the first "
            "map, the number of repeated applications of the first map needed "
            "to return every position to itself, and the first-map images of "
            f"positions {values['points']}. {_AFFINE_OUTPUT}"
        )


@register_generator
class MeasurePreservingMapGenerator(_AffineMeasureDelayGenerator):
    generator_id = "msc28_measure_preserving_v1"
    verifier_id = "msc28_measure_preserving_verifier_v1"
    msc_codes = ("28D05",)
    msc_primary = "28"
    branch_name = "measure_preserving_dynamics"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc28_measure_preserving_family"
    seed_scope = "msc28_measure_preserving_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _measure_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        states = values["states"]
        transition_text = ", ".join(
            f"T({state}) = {states[values['T'][index]]}" for index, state in enumerate(states)
        )
        weight_text = ", ".join(
            f"w({state}) = {values['weights'][index]}" for index, state in enumerate(states)
        )
        event_text = "; ".join(
            f"E{index} contains "
            + (", ".join(states[state] for state in event) if event else "no states")
            for index, event in enumerate(values["events"])
        )
        return (
            f"Let X be the finite state set {', '.join(states)} with normalized "
            f"measure determined by positive weights {weight_text}. The "
            f"permutation T is given by {transition_text}. The events are: "
            f"{event_text}. Starting at {states[values['start']]}, iterate T for "
            f"{values['orbit_steps']} steps and include time 0 in the orbit. Use "
            f"E{values['time_event']} as the time event. Check preimage measure "
            f"invariance for every event and compare its space average with the "
            f"orbit time average. {_MEASURE_OUTPUT}"
        )


@register_generator
class MeasurePreservingMapWordProblemGenerator(MeasurePreservingMapGenerator):
    generator_id = "msc28_measure_preserving_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        states = values["states"]
        transition_text = ", ".join(
            f"{state} moves to {states[values['T'][index]]}" for index, state in enumerate(states)
        )
        weight_text = ", ".join(
            f"{state} has weight {values['weights'][index]}" for index, state in enumerate(states)
        )
        event_text = "; ".join(
            f"E{index} contains "
            + (", ".join(states[state] for state in event) if event else "no states")
            for index, event in enumerate(values["events"])
        )
        return (
            f"A collection of chambers is labelled {', '.join(states)}. Their "
            f"positive occupancy weights are {weight_text}, normalized by the "
            f"total weight. At each step {transition_text}. The observed events "
            f"are: {event_text}. Begin in {states[values['start']]} and record the "
            f"chamber at each of {values['orbit_steps'] + 1} times, including the "
            f"starting time. Select E{values['time_event']} for the time average. "
            f"For every event compare its measure with the measure of its "
            f"preimage, then compare the selected event's space average with its "
            f"time average. {_MEASURE_OUTPUT}"
        )


@register_generator
class DelayEquationGenerator(_AffineMeasureDelayGenerator):
    generator_id = "msc34_delay_equation_v1"
    verifier_id = "msc34_delay_equation_verifier_v1"
    msc_codes = ("34K06",)
    msc_primary = "34"
    branch_name = "delay_differential_equations"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc34_delay_equation_family"
    seed_scope = "msc34_delay_equation_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _delay_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        tau = _exact_fraction(values["tau"])
        a_value = _exact_fraction(values["a"])
        phi = [_exact_fraction(value) for value in values["phi"]]
        forcing = [_exact_fraction(value) for value in values["f"]]
        return (
            "Solve the linear delay differential equation "
            f"y'(t) = {fraction_text(a_value)}*y(t-tau) + f(t) for 0 <= t <= 2*tau, "
            f"where tau = {fraction_text(tau)}, the history is phi(t) = "
            f"{_polynomial_text(phi, 't')} on [-tau,0], and the forcing is f(t) = "
            f"{_polynomial_text(forcing, 't')}. Use y(0) = phi(0), then the "
            "method of steps on the first interval and on the second interval "
            f"with local variable s = t-tau. The polynomial degree bound is "
            f"{values['degree_bound']}. Evaluate at the requested times "
            f"{values['evaluation_points']} in the listed order. {_DELAY_OUTPUT}"
        )


@register_generator
class DelayEquationWordProblemGenerator(DelayEquationGenerator):
    generator_id = "msc34_delay_equation_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        tau = _exact_fraction(values["tau"])
        a_value = _exact_fraction(values["a"])
        phi = [_exact_fraction(value) for value in values["phi"]]
        forcing = [_exact_fraction(value) for value in values["f"]]
        return (
            "A population responds to its size at a fixed earlier time. Its "
            f"density y obeys y'(t) = {fraction_text(a_value)}*y(t-tau) + f(t), "
            f"with delay tau = {fraction_text(tau)}. For the initial history "
            f"interval [-tau,0], y(t) = phi(t) = {_polynomial_text(phi, 't')}, "
            f"and the external input is f(t) = {_polynomial_text(forcing, 't')}. "
            "Continue the solution exactly through the first two delay intervals, "
            "using s = t-tau for the second interval, and report the polynomial "
            f"pieces, continuity and residual checks, and values at "
            f"{values['evaluation_points']}. The degree bound is "
            f"{values['degree_bound']}. {_DELAY_OUTPUT}"
        )


__all__ = [
    "AffineGroupGenerator",
    "AffineGroupWordProblemGenerator",
    "DelayEquationGenerator",
    "DelayEquationWordProblemGenerator",
    "MeasurePreservingMapGenerator",
    "MeasurePreservingMapWordProblemGenerator",
]
