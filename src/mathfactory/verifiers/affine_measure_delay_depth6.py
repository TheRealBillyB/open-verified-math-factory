from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text

_MAX_AFFINE_N = 512
_MAX_AFFINE_POINTS = 32
_MAX_MEASURE_STATES = 64
_MAX_MEASURE_EVENTS = 32
_MAX_ORBIT_STEPS = 512
_MAX_DELAY_COEFFICIENTS = 14
_MAX_DELAY_EVALUATION_POINTS = 16
_MAX_DELAY_DEGREE_BOUND = 40
_MAX_LABEL_LENGTH = 64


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


def _integer(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum},{maximum}]")
    return value


def _fraction(
    value: object,
    *,
    label: str,
    numerator_bound: int = 1_000_000,
    denominator_bound: int = 10_000,
) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError(f"{label} must not be boolean")
    if isinstance(value, int):
        parsed = Fraction(value)
    elif isinstance(value, str) and len(value) <= 256:
        try:
            parsed = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise CandidateParseError(f"{label} must be an exact rational") from exc
    else:
        raise CandidateParseError(f"{label} must be an exact rational")
    if abs(parsed.numerator) > numerator_bound:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= parsed.denominator <= denominator_bound:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    return parsed


def _text(value: Fraction) -> str:
    return fraction_text(value)


def _affine_order_direct(n: int, a: int, b: int) -> int:
    """Find the least order by iterating the affine pair, without a group formula."""

    a_mod = a % n
    b_mod = b % n
    current_a, current_b = 1 % n, 0
    visited: set[tuple[int, int]] = set()
    for order in range(1, n * n + 1):
        if (current_a, current_b) in visited:
            raise CandidateParseError("affine iteration did not reach the identity")
        visited.add((current_a, current_b))
        current_a, current_b = (
            (a_mod * current_a) % n,
            (a_mod * current_b + b_mod) % n,
        )
        if current_a == 1 % n and current_b == 0:
            return order
    raise CandidateParseError("affine multiplicative order exceeds the group bound")


def _affine_solution(
    inputs: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    n = _integer(inputs.get("n"), label="n", minimum=2, maximum=_MAX_AFFINE_N)
    a = _integer(
        inputs.get("a"),
        label="a",
        minimum=-1_000_000,
        maximum=1_000_000,
    )
    b = _integer(
        inputs.get("b"),
        label="b",
        minimum=-1_000_000,
        maximum=1_000_000,
    )
    c = _integer(
        inputs.get("c"),
        label="c",
        minimum=-1_000_000,
        maximum=1_000_000,
    )
    d = _integer(
        inputs.get("d"),
        label="d",
        minimum=-1_000_000,
        maximum=1_000_000,
    )
    if math.gcd(a, n) != 1 or math.gcd(c, n) != 1:
        raise CandidateParseError("a and c must be units modulo n")
    raw_points = inputs.get("points")
    if not isinstance(raw_points, list) or len(raw_points) > _MAX_AFFINE_POINTS:
        raise CandidateParseError("points must be a bounded list")
    points = [
        _integer(
            point,
            label=f"points[{index}]",
            minimum=-1_000_000,
            maximum=1_000_000,
        )
        for index, point in enumerate(raw_points)
    ]

    a_mod = a % n
    b_mod = b % n
    composition = [(a_mod * c) % n, (a_mod * d + b_mod) % n]
    inverse_a = pow(a_mod, -1, n)
    inverse = [inverse_a, (-inverse_a * b_mod) % n]
    order = _affine_order_direct(n, a_mod, b_mod)
    actions = [(a_mod * point + b_mod) % n for point in points]

    # Independent checks use the defining sum and direct powers, not the
    # iteration's internal state.
    if pow(a_mod, order, n) != 1 % n:
        raise CandidateParseError("computed order does not make a^k equal one")
    geometric_sum = sum(pow(a_mod, power, n) for power in range(order)) % n
    if (geometric_sum * b_mod) % n != 0:
        raise CandidateParseError("computed order does not fix the translation part")
    if order > 1:
        previous_sum = sum(pow(a_mod, power, n) for power in range(order - 1)) % n
        if pow(a_mod, order - 1, n) == 1 % n and (previous_sum * b_mod) % n == 0:
            raise CandidateParseError("computed multiplicative order is not least")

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


def _parse_states(value: object) -> list[int | str]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_MEASURE_STATES:
        raise CandidateParseError("states must be a bounded nonempty list")
    states: list[int | str] = []
    identities: set[tuple[type, object]] = set()
    for index, label in enumerate(value):
        if isinstance(label, bool) or not isinstance(label, (int, str)):
            raise CandidateParseError(f"states[{index}] must be an integer or string label")
        if isinstance(label, int) and not -1_000_000 <= label <= 1_000_000:
            raise CandidateParseError(f"states[{index}] is too large")
        if isinstance(label, str) and (
            not label or len(label) > _MAX_LABEL_LENGTH or any(ord(ch) < 32 for ch in label)
        ):
            raise CandidateParseError(f"states[{index}] is not a safe label")
        identity = (type(label), label)
        if identity in identities:
            raise CandidateParseError("state labels must be unique")
        identities.add(identity)
        states.append(label)
    return states


def _parse_weights(value: object, state_count: int) -> list[int]:
    if not isinstance(value, list) or len(value) != state_count:
        raise CandidateParseError("weights must have one entry per state")
    return [
        _integer(
            weight,
            label=f"weights[{index}]",
            minimum=1,
            maximum=1_000_000,
        )
        for index, weight in enumerate(value)
    ]


def _parse_permutation(value: object, state_count: int) -> list[int]:
    if not isinstance(value, list) or len(value) != state_count:
        raise CandidateParseError("T must have one image per state")
    permutation = [
        _integer(
            image,
            label=f"T[{index}]",
            minimum=0,
            maximum=state_count - 1,
        )
        for index, image in enumerate(value)
    ]
    if sorted(permutation) != list(range(state_count)):
        raise CandidateParseError("T must be a permutation of the state indices")
    return permutation


def _parse_events(
    value: object,
    state_count: int,
) -> list[list[int]]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_MEASURE_EVENTS:
        raise CandidateParseError("events must be a bounded nonempty list")
    events: list[list[int]] = []
    for event_index, raw_event in enumerate(value):
        if not isinstance(raw_event, list) or len(raw_event) > state_count:
            raise CandidateParseError(f"events[{event_index}] must be an index subset")
        event = [
            _integer(
                state_index,
                label=f"events[{event_index}][{position}]",
                minimum=0,
                maximum=state_count - 1,
            )
            for position, state_index in enumerate(raw_event)
        ]
        if len(set(event)) != len(event):
            raise CandidateParseError(f"events[{event_index}] has duplicate indices")
        events.append(sorted(event))
    return events


def _measure_solution(
    inputs: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    states = _parse_states(inputs.get("states"))
    state_count = len(states)
    weights = _parse_weights(inputs.get("weights"), state_count)
    permutation = _parse_permutation(inputs.get("T"), state_count)
    events = _parse_events(inputs.get("events"), state_count)
    start = _integer(
        inputs.get("start"),
        label="start",
        minimum=0,
        maximum=state_count - 1,
    )
    orbit_steps = _integer(
        inputs.get("orbit_steps"),
        label="orbit_steps",
        minimum=0,
        maximum=_MAX_ORBIT_STEPS,
    )
    time_event = _integer(
        inputs.get("time_event"),
        label="time_event",
        minimum=0,
        maximum=len(events) - 1,
    )

    total_weight = sum(weights)
    invariance_checks: list[dict[str, Any]] = []
    event_measures: list[Fraction] = []
    for event_index, event in enumerate(events):
        event_set = set(event)
        preimage = [index for index, image in enumerate(permutation) if image in event_set]
        measure_event = Fraction(
            sum(weights[index] for index in event),
            total_weight,
        )
        measure_preimage = Fraction(
            sum(weights[index] for index in preimage),
            total_weight,
        )
        event_measures.append(measure_event)
        invariance_checks.append(
            {
                "event": event_index,
                "preimage": preimage,
                "measure_event": _text(measure_event),
                "measure_preimage": _text(measure_preimage),
                "holds": measure_event == measure_preimage,
            },
        )

    orbit_indices = [start]
    for _ in range(orbit_steps):
        orbit_indices.append(permutation[orbit_indices[-1]])
    orbit = [states[index] for index in orbit_indices]
    selected_event = set(events[time_event])
    hits = sum(1 for index in orbit_indices if index in selected_event)
    time_average = Fraction(hits, orbit_steps + 1)
    space_average = event_measures[time_event]
    difference = time_average - space_average
    birkhoff_holds = difference == 0

    answer = {
        "invariance_checks": invariance_checks,
        "orbit": orbit,
        "space_average": _text(space_average),
        "time_average": _text(time_average),
        "birkhoff_difference": _text(difference),
        "birkhoff_holds": birkhoff_holds,
    }
    steps = (
        step_text(
            "preimage_measure_invariance",
            invariance_checks=invariance_checks,
        ),
        step_text(
            "orbit_time_average",
            orbit=orbit,
            time_average=_text(time_average),
        ),
        step_text(
            "space_average_comparison",
            space_average=_text(space_average),
            birkhoff_difference=_text(difference),
            birkhoff_holds=birkhoff_holds,
        ),
    )
    return answer, steps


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
        [_text(coefficient), [power]]
        for power, coefficient in enumerate(_trim(polynomial))
        if coefficient
    ]


def _delay_coefficients(
    inputs: Mapping[str, Any],
    *,
    primary: str,
    aliases: tuple[str, ...],
) -> list[Fraction]:
    value: object = None
    found = False
    for key in (primary, *aliases):
        if key in inputs:
            value = inputs[key]
            found = True
            break
    if not found:
        raise CandidateParseError(f"missing {primary} coefficients")
    if not isinstance(value, list) or len(value) > _MAX_DELAY_COEFFICIENTS:
        raise CandidateParseError(f"{primary} must be a bounded coefficient list")
    return _trim(
        [
            _fraction(coefficient, label=f"{primary}[{index}]")
            for index, coefficient in enumerate(value)
        ],
    )


def _delay_solution(
    inputs: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    tau = _fraction(inputs.get("tau"), label="tau")
    if tau <= 0:
        raise CandidateParseError("tau must be positive")
    a_value = _fraction(inputs.get("a"), label="a")
    phi = _delay_coefficients(
        inputs,
        primary="phi",
        aliases=("history", "history_coefficients"),
    )
    forcing = _delay_coefficients(
        inputs,
        primary="f",
        aliases=("forcing", "forcing_coefficients"),
    )
    raw_degree_bound = inputs.get("degree_bound")
    if raw_degree_bound is not None:
        _integer(
            raw_degree_bound,
            label="degree_bound",
            minimum=0,
            maximum=_MAX_DELAY_DEGREE_BOUND,
        )
    raw_evaluation_points = inputs.get("evaluation_points", [])
    if (
        not isinstance(raw_evaluation_points, list)
        or len(raw_evaluation_points) > _MAX_DELAY_EVALUATION_POINTS
    ):
        raise CandidateParseError("evaluation_points must be a bounded list")
    evaluation_points = [
        _fraction(point, label=f"evaluation_points[{index}]")
        for index, point in enumerate(raw_evaluation_points)
    ]
    for index, point in enumerate(evaluation_points):
        if point < -tau or point > 2 * tau:
            raise CandidateParseError(
                f"evaluation_points[{index}] lies outside [-tau,2*tau]",
            )

    first_derivative = _poly_add(
        _poly_scale(_poly_shift(phi, -tau), a_value),
        forcing,
    )
    interval_0 = _poly_integral(first_derivative, phi[0])
    local_forcing = _poly_shift(forcing, tau)
    second_derivative = _poly_add(
        _poly_scale(interval_0, a_value),
        local_forcing,
    )
    interval_1 = _poly_integral(
        second_derivative,
        _poly_evaluate(interval_0, tau),
    )

    history_at_zero = _poly_evaluate(phi, Fraction(0))
    if _poly_evaluate(interval_0, Fraction(0)) != history_at_zero:
        raise CandidateParseError("first interval does not match the history at zero")
    continuity_0 = _poly_evaluate(interval_0, Fraction(0)) - history_at_zero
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
            _poly_scale(local_forcing, Fraction(-1)),
        ),
    )

    evaluations: list[str] = []
    for time_value in evaluation_points:
        if time_value < 0:
            value = _poly_evaluate(phi, time_value)
        elif time_value <= tau:
            value = _poly_evaluate(interval_0, time_value)
        else:
            value = _poly_evaluate(interval_1, time_value - tau)
        evaluations.append(_text(value))

    answer = {
        "interval_0": _terms_json(interval_0),
        "interval_1": _terms_json(interval_1),
        "continuity_at_0": _text(continuity_0),
        "continuity_at_tau": _text(continuity_tau),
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
    return answer, steps


@register_verifier
class AffineGroupVerifier(L3SpecVerifierBase):
    verifier_id = "msc20_affine_group_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "affine_group")
        return _affine_solution(inputs)


@register_verifier
class MeasurePreservingMapVerifier(L3SpecVerifierBase):
    verifier_id = "msc28_measure_preserving_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "measure_preserving_map")
        return _measure_solution(inputs)


@register_verifier
class DelayEquationVerifier(L3SpecVerifierBase):
    verifier_id = "msc34_delay_equation_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "delay_differential_equation")
        return _delay_solution(inputs)


__all__ = [
    "AffineGroupVerifier",
    "DelayEquationVerifier",
    "MeasurePreservingMapVerifier",
]
