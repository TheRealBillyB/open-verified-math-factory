from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value, parse_bounded_fraction

_MAX_OUTCOMES = 16
_MAX_OUTCOME_VALUE = 10_000
_MAX_OUTCOME_WEIGHT = 1_000_000
_MAX_THRESHOLD = 10_000

_MAX_STATES = 8
_MAX_ACTIONS = 6
_MAX_OBSERVATIONS = 8
_MAX_PRIOR_WEIGHT = 1_000_000
_MAX_LIKELIHOOD = 10_000

_MAX_CONTROL_SIZE = 4
_MAX_MARKOV_STEPS = 24
_MAX_EXACT_NUMERATOR = 1_000_000
_MAX_EXACT_DENOMINATOR = 10_000


def _normalize_exact(value: object) -> object:
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("number", Fraction(value))
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is not None:
            return ("number", parsed)
        return ("string", value)
    if isinstance(value, list):
        return ("list", tuple(_normalize_exact(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((key, _normalize_exact(item)) for key, item in value.items())),
        )
    raise CandidateParseError("answer contains a non-exact JSON value")


def _assert_exact_json_equal(candidate: object, expected: object, *, label: str) -> None:
    if _normalize_exact(candidate) != _normalize_exact(expected):
        raise CandidateParseError(f"{label} does not match")


class _NullSafeL3SpecVerifierBase(L3SpecVerifierBase):
    """L3 verifier supporting exact JSON null for undefined scalar quantities."""

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        expected_answer, expected_steps = self.derive_solution(spec)
        candidate = parse_json_answer(candidate_answer)
        _assert_exact_json_equal(candidate, expected_answer, label="candidate answer")
        checks = ["answer_verified"]
        if steps:
            if isinstance(steps, str) or len(steps) != len(expected_steps):
                raise CandidateParseError("step count does not match the derivation")
            for index, (supplied, expected) in enumerate(zip(steps, expected_steps, strict=True)):
                try:
                    supplied_value = parse_json_answer(supplied)
                    expected_value = parse_json_answer(expected)
                except CandidateParseError as exc:
                    raise CandidateParseError(f"step {index} is not valid canonical JSON") from exc
                _assert_exact_json_equal(
                    supplied_value,
                    expected_value,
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


def _bounded_int(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} must lie in [{minimum},{maximum}]")
    return value


def _exact_rational(
    value: object,
    *,
    label: str,
    numerator_bound: int = _MAX_EXACT_NUMERATOR,
    denominator_bound: int = _MAX_EXACT_DENOMINATOR,
) -> Fraction:
    if isinstance(value, str) and len(value) > 64:
        raise CandidateParseError(f"{label} is too long")
    result = fraction_value(value, label=label)
    if abs(result.numerator) > numerator_bound or result.denominator > denominator_bound:
        raise CandidateParseError(f"{label} is outside the supported range")
    return result


def _parse_concentration_inputs(
    spec: Mapping[str, Any],
) -> tuple[list[tuple[int, int]], int, Fraction]:
    inputs = _require_inputs(spec, "concentration_bound")
    raw_outcomes = inputs.get("outcomes")
    if not isinstance(raw_outcomes, list) or not 1 <= len(raw_outcomes) <= _MAX_OUTCOMES:
        raise CandidateParseError("outcomes must be a nonempty bounded list")
    outcomes: list[tuple[int, int]] = []
    for index, raw_outcome in enumerate(raw_outcomes):
        if not isinstance(raw_outcome, list) or len(raw_outcome) != 2:
            raise CandidateParseError(f"outcome {index} must be a [value, weight] pair")
        value = _bounded_int(
            raw_outcome[0],
            label=f"outcomes[{index}][0]",
            minimum=0,
            maximum=_MAX_OUTCOME_VALUE,
        )
        weight = _bounded_int(
            raw_outcome[1],
            label=f"outcomes[{index}][1]",
            minimum=0,
            maximum=_MAX_OUTCOME_WEIGHT,
        )
        outcomes.append((value, weight))
    if sum(weight for _, weight in outcomes) <= 0:
        raise CandidateParseError("total outcome weight must be positive")

    raw_threshold = inputs.get("a", inputs.get("threshold"))
    threshold = _bounded_int(
        raw_threshold,
        label="a",
        minimum=1,
        maximum=_MAX_THRESHOLD,
    )
    raw_deviation = inputs.get("k", inputs.get("deviation"))
    deviation = _exact_rational(raw_deviation, label="k")
    if deviation <= 0:
        raise CandidateParseError("k must be positive")
    return outcomes, threshold, deviation


def _concentration_derivation(
    outcomes: Sequence[tuple[int, int]],
    threshold: int,
    deviation: Fraction,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    total_weight = sum(weight for _, weight in outcomes)
    mean = sum((Fraction(value) * weight for value, weight in outcomes), Fraction(0)) / total_weight
    second_moment = (
        sum(
            (Fraction(value) * value * weight for value, weight in outcomes),
            Fraction(0),
        )
        / total_weight
    )
    variance = second_moment - mean * mean
    markov_bound = min(Fraction(1), mean / threshold)
    chebyshev_bound = min(Fraction(1), variance / (deviation * deviation))
    tail_ge = Fraction(
        sum(weight for value, weight in outcomes if value >= threshold),
        total_weight,
    )
    tail_abs_deviation_ge = Fraction(
        sum(weight for value, weight in outcomes if abs(Fraction(value) - mean) >= deviation),
        total_weight,
    )
    markov_slack = markov_bound - tail_ge
    chebyshev_slack = chebyshev_bound - tail_abs_deviation_ge
    bounds_hold = bool(tail_ge <= markov_bound and tail_abs_deviation_ge <= chebyshev_bound)

    answer = {
        "mean": fraction_text(mean),
        "variance": fraction_text(variance),
        "markov_bound": fraction_text(markov_bound),
        "chebyshev_bound": fraction_text(chebyshev_bound),
        "tail_ge": fraction_text(tail_ge),
        "tail_abs_deviation_ge": fraction_text(tail_abs_deviation_ge),
        "markov_slack": fraction_text(markov_slack),
        "chebyshev_slack": fraction_text(chebyshev_slack),
        "bounds_hold": bounds_hold,
    }
    probabilities = [fraction_text(Fraction(weight, total_weight)) for _, weight in outcomes]
    steps = (
        step_text(
            "normalize_moments",
            total_weight=total_weight,
            probabilities=probabilities,
            mean=fraction_text(mean),
            variance=fraction_text(variance),
        ),
        step_text(
            "exact_tails",
            threshold=threshold,
            deviation=fraction_text(deviation),
            tail_ge=fraction_text(tail_ge),
            tail_abs_deviation_ge=fraction_text(tail_abs_deviation_ge),
        ),
        step_text(
            "bound_slack",
            markov_bound=fraction_text(markov_bound),
            chebyshev_bound=fraction_text(chebyshev_bound),
            markov_slack=fraction_text(markov_slack),
            chebyshev_slack=fraction_text(chebyshev_slack),
            bounds_hold=bounds_hold,
        ),
    )
    return answer, steps


def _parse_name_list(
    value: object,
    *,
    label: str,
    maximum: int,
) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise CandidateParseError(f"{label} must be a nonempty bounded list")
    names: list[str] = []
    for index, name in enumerate(value):
        if not isinstance(name, str) or not name or len(name) > 64:
            raise CandidateParseError(f"{label}[{index}] must be a short name")
        names.append(name)
    if len(set(names)) != len(names):
        raise CandidateParseError(f"{label} entries must be distinct")
    return names


def _parse_bayes_inputs(
    spec: Mapping[str, Any],
) -> tuple[
    list[str],
    list[str],
    list[int],
    list[list[int]],
    int,
    list[list[Fraction]],
]:
    inputs = _require_inputs(spec, "bayes_decision")
    states = _parse_name_list(
        inputs.get("states"),
        label="states",
        maximum=_MAX_STATES,
    )
    actions = _parse_name_list(
        inputs.get("actions"),
        label="actions",
        maximum=_MAX_ACTIONS,
    )

    raw_prior = inputs.get("prior_weights", inputs.get("prior"))
    if not isinstance(raw_prior, list) or len(raw_prior) != len(states):
        raise CandidateParseError("prior weights must align with states")
    prior_weights = [
        _bounded_int(
            value,
            label=f"prior_weights[{index}]",
            minimum=1,
            maximum=_MAX_PRIOR_WEIGHT,
        )
        for index, value in enumerate(raw_prior)
    ]

    raw_likelihoods = inputs.get("likelihoods")
    if (
        not isinstance(raw_likelihoods, list)
        or len(raw_likelihoods) != len(states)
        or not raw_likelihoods
    ):
        raise CandidateParseError("likelihoods must have one row per state")
    observation_count: int | None = None
    likelihoods: list[list[int]] = []
    for row_index, raw_row in enumerate(raw_likelihoods):
        if not isinstance(raw_row, list) or not 1 <= len(raw_row) <= _MAX_OBSERVATIONS:
            raise CandidateParseError(f"likelihood row {row_index} is invalid")
        if observation_count is None:
            observation_count = len(raw_row)
        elif len(raw_row) != observation_count:
            raise CandidateParseError("likelihood rows must have equal length")
        row = [
            _bounded_int(
                value,
                label=f"likelihoods[{row_index}][{column}]",
                minimum=0,
                maximum=_MAX_LIKELIHOOD,
            )
            for column, value in enumerate(raw_row)
        ]
        if sum(row) <= 0:
            raise CandidateParseError(f"likelihood row {row_index} has zero mass")
        likelihoods.append(row)
    if observation_count is None:
        raise CandidateParseError("likelihoods must not be empty")

    raw_observed = inputs.get("observed", inputs.get("observed_index"))
    observed = _bounded_int(
        raw_observed,
        label="observed",
        minimum=0,
        maximum=observation_count - 1,
    )
    if all(row[observed] == 0 for row in likelihoods):
        raise CandidateParseError("observed likelihood column has zero mass")

    raw_losses = inputs.get("loss_table", inputs.get("losses"))
    if not isinstance(raw_losses, list) or len(raw_losses) != len(states):
        raise CandidateParseError("loss table must have one row per state")
    loss_table: list[list[Fraction]] = []
    for row_index, raw_row in enumerate(raw_losses):
        if not isinstance(raw_row, list) or len(raw_row) != len(actions):
            raise CandidateParseError(f"loss row {row_index} must have one entry per action")
        loss_table.append(
            [
                _exact_rational(
                    value,
                    label=f"loss_table[{row_index}][{column}]",
                )
                for column, value in enumerate(raw_row)
            ]
        )
    loss_type = inputs.get("loss_type")
    if loss_type is not None:
        if loss_type not in {"quadratic", "absolute", "zero_one"}:
            raise CandidateParseError("loss_type is not supported")
        if loss_type == "zero_one":
            for state_index in range(len(states)):
                for action_index in range(len(actions)):
                    expected = Fraction(1 if state_index != action_index else 0)
                    if loss_table[state_index][action_index] != expected:
                        raise CandidateParseError("zero-one loss table is inconsistent")
        else:
            raw_state_values = inputs.get("state_values")
            raw_action_values = inputs.get("action_values")
            if (
                not isinstance(raw_state_values, list)
                or len(raw_state_values) != len(states)
                or not isinstance(raw_action_values, list)
                or len(raw_action_values) != len(actions)
            ):
                raise CandidateParseError("structured losses require state/action values")
            state_values = [
                _bounded_int(
                    value,
                    label=f"state_values[{index}]",
                    minimum=-_MAX_EXACT_NUMERATOR,
                    maximum=_MAX_EXACT_NUMERATOR,
                )
                for index, value in enumerate(raw_state_values)
            ]
            action_values = [
                _bounded_int(
                    value,
                    label=f"action_values[{index}]",
                    minimum=-_MAX_EXACT_NUMERATOR,
                    maximum=_MAX_EXACT_NUMERATOR,
                )
                for index, value in enumerate(raw_action_values)
            ]
            for state_index, state_value in enumerate(state_values):
                for action_index, action_value in enumerate(action_values):
                    difference = state_value - action_value
                    expected = (
                        Fraction(difference * difference)
                        if loss_type == "quadratic"
                        else Fraction(abs(difference))
                    )
                    if loss_table[state_index][action_index] != expected:
                        raise CandidateParseError("loss table does not match the stated loss rule")
    return states, actions, prior_weights, likelihoods, observed, loss_table


def _bayes_derivation(
    states: Sequence[str],
    actions: Sequence[str],
    prior_weights: Sequence[int],
    likelihoods: Sequence[Sequence[int]],
    observed: int,
    loss_table: Sequence[Sequence[Fraction]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    evidence = [
        Fraction(prior_weights[index]) * likelihoods[index][observed]
        for index in range(len(states))
    ]
    evidence_total = sum(evidence, Fraction(0))
    if evidence_total <= 0:
        raise CandidateParseError("posterior evidence has zero total mass")
    posterior = [value / evidence_total for value in evidence]

    expected_losses = []
    for action_index in range(len(actions)):
        expected_losses.append(
            sum(
                (
                    posterior[state_index] * loss_table[state_index][action_index]
                    for state_index in range(len(states))
                ),
                Fraction(0),
            )
        )
    best_index = 0
    for action_index in range(1, len(actions)):
        if expected_losses[action_index] < expected_losses[best_index]:
            best_index = action_index
    bayes_action = actions[best_index]
    bayes_risk = expected_losses[best_index]

    posterior_text = [fraction_text(value) for value in posterior]
    expected_loss_text = [fraction_text(value) for value in expected_losses]
    answer = {
        "posterior": posterior_text,
        "posterior_expected_loss": expected_loss_text,
        "bayes_action": bayes_action,
        "bayes_risk": fraction_text(bayes_risk),
    }
    steps = (
        step_text(
            "posterior_normalize",
            observed=observed,
            evidence_weights=[fraction_text(value) for value in evidence],
            evidence_total=fraction_text(evidence_total),
            posterior=posterior_text,
        ),
        step_text(
            "posterior_expected_loss",
            posterior_expected_loss=expected_loss_text,
        ),
        step_text(
            "bayes_decision",
            action_order=list(actions),
            bayes_action=bayes_action,
            bayes_risk=fraction_text(bayes_risk),
        ),
    )
    return answer, steps


def _polynomial_trim(polynomial: Sequence[Fraction]) -> list[Fraction]:
    result = [Fraction(value) for value in polynomial]
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _polynomial_add(
    left: Sequence[Fraction],
    right: Sequence[Fraction],
) -> list[Fraction]:
    size = max(len(left), len(right))
    return _polynomial_trim(
        [
            (left[index] if index < len(left) else Fraction(0))
            + (right[index] if index < len(right) else Fraction(0))
            for index in range(size)
        ]
    )


def _polynomial_subtract(
    left: Sequence[Fraction],
    right: Sequence[Fraction],
) -> list[Fraction]:
    size = max(len(left), len(right))
    return _polynomial_trim(
        [
            (left[index] if index < len(left) else Fraction(0))
            - (right[index] if index < len(right) else Fraction(0))
            for index in range(size)
        ]
    )


def _polynomial_scale(
    polynomial: Sequence[Fraction],
    scalar: Fraction,
) -> list[Fraction]:
    return _polynomial_trim([value * scalar for value in polynomial])


def _polynomial_multiply(
    left: Sequence[Fraction],
    right: Sequence[Fraction],
) -> list[Fraction]:
    product = [Fraction(0) for _ in range(len(left) + len(right) - 1)]
    for left_index, left_value in enumerate(left):
        for right_index, right_value in enumerate(right):
            product[left_index + right_index] += left_value * right_value
    return _polynomial_trim(product)


def _polynomial_determinant(matrix: Sequence[Sequence[Sequence[Fraction]]]) -> list[Fraction]:
    size = len(matrix)
    if size == 0:
        return [Fraction(1)]
    if size == 1:
        return _polynomial_trim(matrix[0][0])
    determinant = [Fraction(0)]
    for column in range(size):
        minor = [
            [matrix[row][index] for index in range(size) if index != column]
            for row in range(1, size)
        ]
        term = _polynomial_multiply(
            matrix[0][column],
            _polynomial_determinant(minor),
        )
        if column % 2:
            determinant = _polynomial_subtract(determinant, term)
        else:
            determinant = _polynomial_add(determinant, term)
    return _polynomial_trim(determinant)


def _polynomial_adjugate(
    matrix: Sequence[Sequence[Sequence[Fraction]]],
) -> list[list[list[Fraction]]]:
    size = len(matrix)
    adjugate: list[list[list[Fraction]]] = [
        [[Fraction(0)] for _ in range(size)] for _ in range(size)
    ]
    for row in range(size):
        for column in range(size):
            minor = [
                [
                    matrix[minor_row][minor_column]
                    for minor_column in range(size)
                    if minor_column != row
                ]
                for minor_row in range(size)
                if minor_row != column
            ]
            cofactor = _polynomial_determinant(minor)
            if (row + column) % 2:
                cofactor = _polynomial_scale(cofactor, Fraction(-1))
            adjugate[row][column] = cofactor
    return adjugate


def _solve_linear_system(
    matrix: Sequence[Sequence[Fraction]],
    right_hand_side: Sequence[Fraction],
) -> list[Fraction] | None:
    size = len(matrix)
    augmented = [
        [Fraction(value) for value in row] + [Fraction(right_hand_side[index])]
        for index, row in enumerate(matrix)
    ]
    for column in range(size):
        pivot = next(
            (row_index for row_index in range(column, size) if augmented[row_index][column] != 0),
            None,
        )
        if pivot is None:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row_index in range(size):
            if row_index == column:
                continue
            factor = augmented[row_index][column]
            if factor:
                augmented[row_index] = [
                    value - factor * pivot_entry
                    for value, pivot_entry in zip(
                        augmented[row_index],
                        augmented[column],
                        strict=True,
                    )
                ]
    return [augmented[index][size] for index in range(size)]


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _matrix_vector_product(
    matrix: Sequence[Sequence[Fraction]],
    vector: Sequence[Fraction],
) -> list[Fraction]:
    return [
        sum((value * vector[index] for index, value in enumerate(row)), Fraction(0))
        for row in matrix
    ]


def _transfer_series(
    denominator: Sequence[Fraction],
    numerator: Sequence[Fraction],
    count: int,
) -> list[Fraction]:
    degree = len(denominator) - 1
    series: list[Fraction] = []
    for index in range(count):
        numerator_index = degree - index
        value = numerator[numerator_index] if 0 <= numerator_index < len(numerator) else Fraction(0)
        for lag in range(1, min(index, degree) + 1):
            value -= denominator[degree - lag] * series[index - lag]
        series.append(value)
    return series


def _parse_matrix_entry(
    value: object,
    *,
    label: str,
) -> Fraction:
    return _exact_rational(
        value,
        label=label,
        numerator_bound=_MAX_EXACT_NUMERATOR,
        denominator_bound=_MAX_EXACT_DENOMINATOR,
    )


def _parse_square_matrix(
    value: object,
    *,
    label: str,
    size: int,
) -> list[list[Fraction]]:
    if not isinstance(value, list) or len(value) != size:
        raise CandidateParseError(f"{label} must be a square matrix")
    matrix: list[list[Fraction]] = []
    for row_index, raw_row in enumerate(value):
        if not isinstance(raw_row, list) or len(raw_row) != size:
            raise CandidateParseError(f"{label} row {row_index} has wrong length")
        matrix.append(
            [
                _parse_matrix_entry(
                    entry,
                    label=f"{label}[{row_index}][{column}]",
                )
                for column, entry in enumerate(raw_row)
            ]
        )
    return matrix


def _parse_column_vector(
    value: object,
    *,
    label: str,
    size: int,
) -> list[Fraction]:
    if not isinstance(value, list) or len(value) != size:
        raise CandidateParseError(f"{label} must be an n by 1 column")
    vector: list[Fraction] = []
    for index, entry in enumerate(value):
        if isinstance(entry, list):
            if len(entry) != 1:
                raise CandidateParseError(f"{label}[{index}] must have one entry")
            entry = entry[0]
        vector.append(_parse_matrix_entry(entry, label=f"{label}[{index}]"))
    return vector


def _parse_row_vector(
    value: object,
    *,
    label: str,
    size: int,
) -> list[Fraction]:
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or len(value) != size:
        raise CandidateParseError(f"{label} must be a 1 by n row")
    return [
        _parse_matrix_entry(entry, label=f"{label}[0][{index}]")
        for index, entry in enumerate(value)
    ]


def _parse_control_inputs(
    spec: Mapping[str, Any],
) -> tuple[
    list[list[Fraction]],
    list[Fraction],
    list[Fraction],
    Fraction,
    int,
]:
    inputs = _require_inputs(spec, "discrete_control")
    raw_a = inputs.get("A")
    if not isinstance(raw_a, list) or not 1 <= len(raw_a) <= _MAX_CONTROL_SIZE:
        raise CandidateParseError("A must be a square matrix of size at most four")
    size = len(raw_a)
    matrix_a = _parse_square_matrix(raw_a, label="A", size=size)
    vector_b = _parse_column_vector(inputs.get("B"), label="B", size=size)
    vector_c = _parse_row_vector(inputs.get("C"), label="C", size=size)
    feedthrough = _parse_matrix_entry(inputs.get("D"), label="D")
    raw_steps = inputs.get("markov_steps", inputs.get("K"))
    markov_steps = _bounded_int(
        raw_steps,
        label="markov_steps",
        minimum=0,
        maximum=_MAX_MARKOV_STEPS,
    )
    return matrix_a, vector_b, vector_c, feedthrough, markov_steps


def _control_derivation(
    matrix_a: Sequence[Sequence[Fraction]],
    vector_b: Sequence[Fraction],
    vector_c: Sequence[Fraction],
    feedthrough: Fraction,
    markov_steps: int,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    size = len(matrix_a)
    z_identity_minus_a: list[list[list[Fraction]]] = [
        [
            ([-matrix_a[row][column], Fraction(1)] if row == column else [-matrix_a[row][column]])
            for column in range(size)
        ]
        for row in range(size)
    ]
    denominator = _polynomial_trim(_polynomial_determinant(z_identity_minus_a))
    if len(denominator) != size + 1 or denominator[-1] != 1:
        raise CandidateParseError("characteristic polynomial is not monic of degree n")
    adjugate = _polynomial_adjugate(z_identity_minus_a)

    resolvent_numerator = [Fraction(0)]
    for row in range(size):
        for column in range(size):
            term = _polynomial_scale(
                adjugate[row][column],
                vector_c[row] * vector_b[column],
            )
            resolvent_numerator = _polynomial_add(resolvent_numerator, term)
    while len(resolvent_numerator) < size:
        resolvent_numerator.append(Fraction(0))
    numerator = _polynomial_add(
        _polynomial_scale(denominator, feedthrough),
        resolvent_numerator,
    )
    numerator = _polynomial_trim(numerator)
    while len(numerator) < size + 1:
        numerator.append(Fraction(0))
    if len(numerator) != size + 1:
        raise CandidateParseError("transfer numerator has unexpected degree")

    markov_parameters = [feedthrough]
    state = list(vector_b)
    for _ in range(markov_steps):
        markov_parameters.append(_dot(vector_c, state))
        state = _matrix_vector_product(matrix_a, state)

    series = _transfer_series(denominator, numerator, markov_steps + 1)
    if series != markov_parameters:
        raise CandidateParseError(
            "transfer numerator and denominator do not reproduce Markov parameters"
        )

    identity = [
        [Fraction(1 if row == column else 0) for column in range(size)] for row in range(size)
    ]
    shifted = [
        [identity[row][column] - matrix_a[row][column] for column in range(size)]
        for row in range(size)
    ]
    solution = _solve_linear_system(shifted, vector_b)
    if solution is None:
        dc_gain: Fraction | None = None
    else:
        dc_gain = feedthrough + _dot(vector_c, solution)

    denominator_text = [fraction_text(value) for value in denominator]
    numerator_text = [fraction_text(value) for value in numerator]
    resolvent_text = [fraction_text(value) for value in resolvent_numerator]
    markov_text = [fraction_text(value) for value in markov_parameters]
    dc_gain_text = None if dc_gain is None else fraction_text(dc_gain)
    answer = {
        "denominator": denominator_text,
        "numerator": numerator_text,
        "markov_parameters": markov_text,
        "dc_gain": dc_gain_text,
    }
    steps = (
        step_text(
            "characteristic_resolvent",
            denominator=denominator_text,
            numerator=numerator_text,
            resolvent_numerator=resolvent_text,
        ),
        step_text(
            "markov_parameters",
            markov_steps=markov_steps,
            markov_parameters=markov_text,
        ),
        step_text(
            "dc_gain",
            invertible=solution is not None,
            dc_gain=dc_gain_text,
        ),
    )
    return answer, steps


@register_verifier
class ConcentrationBoundVerifier(L3SpecVerifierBase):
    verifier_id = "msc60_concentration_bound_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        outcomes, threshold, deviation = _parse_concentration_inputs(spec)
        return _concentration_derivation(outcomes, threshold, deviation)


@register_verifier
class BayesDecisionVerifier(L3SpecVerifierBase):
    verifier_id = "msc62_bayes_decision_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        (
            states,
            actions,
            prior_weights,
            likelihoods,
            observed,
            loss_table,
        ) = _parse_bayes_inputs(spec)
        return _bayes_derivation(
            states,
            actions,
            prior_weights,
            likelihoods,
            observed,
            loss_table,
        )


@register_verifier
class DiscreteControlVerifier(_NullSafeL3SpecVerifierBase):
    verifier_id = "msc93_discrete_control_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        matrix_a, vector_b, vector_c, feedthrough, markov_steps = _parse_control_inputs(spec)
        return _control_derivation(
            matrix_a,
            vector_b,
            vector_c,
            feedthrough,
            markov_steps,
        )
