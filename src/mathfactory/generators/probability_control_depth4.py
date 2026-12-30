from __future__ import annotations

import random
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_CONCENTRATION_FIELDS = [
    "mean",
    "variance",
    "markov_bound",
    "chebyshev_bound",
    "tail_ge",
    "tail_abs_deviation_ge",
    "markov_slack",
    "chebyshev_slack",
    "bounds_hold",
]

_BAYES_FIELDS = [
    "posterior",
    "posterior_expected_loss",
    "bayes_action",
    "bayes_risk",
]

_CONTROL_FIELDS = [
    "denominator",
    "numerator",
    "markov_parameters",
    "dc_gain",
]

_CONCENTRATION_OUTPUT = (
    "Normalize the weights to probabilities p_x = w_x/W, where W is the total "
    "weight. Let mu = E[X] and variance v = E[X^2] - mu^2. For the stated "
    "threshold a and deviation k, tail_ge = P(X >= a) and "
    "tail_abs_deviation_ge = P(|X - mu| >= k). Define markov_bound = "
    "min(1, mu/a), chebyshev_bound = min(1, v/k^2), markov_slack = "
    "markov_bound - tail_ge, and chebyshev_slack = chebyshev_bound - "
    "tail_abs_deviation_ge. bounds_hold is true exactly when both exact tails "
    "are at most their corresponding bounds. Return a JSON object with exactly "
    "the keys mean, variance, markov_bound, chebyshev_bound, tail_ge, "
    "tail_abs_deviation_ge, markov_slack, chebyshev_slack, and bounds_hold. "
    'Every rational entry must be an exact string such as "3" or "-2/7"; '
    "bounds_hold is a JSON boolean."
)

_BAYES_OUTPUT = (
    "Condition on the stated observation index j. For state i the posterior "
    "is proportional to prior_weight_i * likelihood[i][j], and the posterior "
    "list is normalized in state-list order. posterior_expected_loss[j] is "
    "the posterior expectation of the loss of action j, in action-list order. "
    "bayes_action is the action attaining the smallest posterior expected "
    "loss, choosing the first such action in action-list order when there is "
    "a tie, and bayes_risk is that minimum. Return a JSON object with exactly "
    "the keys posterior, posterior_expected_loss, bayes_action, and "
    "bayes_risk. Posterior and loss entries and bayes_risk are exact rational "
    "strings; bayes_action is the action name."
)

_CONTROL_OUTPUT = (
    "Write the monic characteristic polynomial det(zI - A) and the transfer "
    "numerator N(z) = D*det(zI - A) + C*adj(zI - A)*B in ascending coefficient "
    "order, from the constant term through z^n, including zero coefficients "
    "when needed. The transfer function is H(z) = N(z)/det(zI - A) without "
    "cancelling common factors. The Markov parameters are h_0 = D and "
    "h_i = C*A^(i-1)*B for i >= 1, listed as h_0 through h_K. The DC gain is "
    "H(1) = D + C*(I - A)^(-1)*B when I - A is invertible, and null otherwise. "
    "Return a JSON object with exactly the keys denominator, numerator, "
    "markov_parameters, and dc_gain. The first two entries are ascending "
    "coefficient lists of exact rational strings, markov_parameters is the "
    "list of K+1 exact rational strings, and dc_gain is an exact rational "
    "string or null."
)


def _concentration_solution(
    outcomes: Sequence[Sequence[int]],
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


def _concentration_inputs(
    rng: random.Random,
    difficulty: int,
) -> dict[str, Any]:
    max_support = min(9, 3 + (difficulty - 1) * 6 // 9)
    min_support = max(2, max_support - 2)
    support_size = rng.randint(min_support, max_support)
    value_bound = 4 + 2 * difficulty
    weight_bound = 2 + 2 * difficulty

    values = sorted(rng.sample(range(value_bound + 1), support_size))
    weights = [rng.randint(0, weight_bound) for _ in range(support_size)]
    if not any(weights):
        weights[rng.randrange(support_size)] = rng.randint(1, weight_bound)
    threshold = rng.randint(1, value_bound + 2)
    deviation = Fraction(
        rng.randint(1, value_bound),
        rng.randint(1, 1 + difficulty // 2),
    )
    return {
        "outcomes": [[value, weight] for value, weight in zip(values, weights, strict=True)],
        "a": threshold,
        "k": fraction_text(deviation),
    }


def _concentration_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "concentration_bound",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_CONCENTRATION_FIELDS),
        },
    }


def _support_text(outcomes: Sequence[Sequence[int]]) -> str:
    return ", ".join(f"value {value} with weight {weight}" for value, weight in outcomes)


def _concentration_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    outcomes = inputs["outcomes"]
    threshold = inputs["a"]
    deviation = inputs["k"]
    if word:
        opening = (
            "A quality audit assigns each inspected item a nonnegative integer "
            "defect score. The recorded scores and their frequency weights are "
            f"{_support_text(outcomes)}. One item is drawn at random from this "
            "weighted batch, so an outcome with a larger weight is more likely. "
            f"An item is flagged when its score is at least {threshold}, and a "
            f"separate tolerance check uses a deviation of at least {deviation} "
            "from the batch mean. Compare the exact tail probabilities with the "
            "distribution-free bounds. "
        )
    else:
        opening = (
            "Let X be a nonnegative integer-valued random variable on a finite "
            "support. Its value/weight table is "
            f"{_support_text(outcomes)}. The threshold is a = {threshold}, and "
            f"the deviation parameter is k = {deviation}. "
        )
    return opening + _CONCENTRATION_OUTPUT


def _bayes_solution(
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


def _bayes_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    max_states = 2 + (difficulty - 1) * 4 // 9
    min_states = max(2, max_states - 2)
    state_count = rng.randint(min_states, max_states)

    loss_type = ("quadratic", "absolute", "zero_one")[rng.randrange(3)]
    if loss_type == "zero_one":
        action_count = state_count
    else:
        max_actions = 2 + (difficulty - 1) * 3 // 9
        min_actions = max(2, max_actions - 1)
        action_count = rng.randint(min_actions, max_actions)

    max_observations = 2 + (difficulty - 1) * 4 // 9
    min_observations = max(2, max_observations - 2)
    observation_count = rng.randint(min_observations, max_observations)

    states = [f"s{index}" for index in range(state_count)]
    actions = [f"a{index}" for index in range(action_count)]
    observed = rng.randrange(observation_count)
    prior_bound = 2 + 2 * difficulty
    prior_weights = [rng.randint(1, prior_bound) for _ in range(state_count)]

    likelihood_bound = 2 + difficulty
    likelihoods: list[list[int]] = []
    for _ in range(state_count):
        row = [rng.randint(0, likelihood_bound) for _ in range(observation_count)]
        if not any(row):
            row[rng.randrange(observation_count)] = rng.randint(1, likelihood_bound)
        likelihoods.append(row)
    if all(row[observed] == 0 for row in likelihoods):
        row_index = rng.randrange(state_count)
        likelihoods[row_index][observed] = rng.randint(1, likelihood_bound)

    if loss_type == "zero_one":
        losses = [
            [
                Fraction(0 if state_index == action_index else 1)
                for action_index in range(action_count)
            ]
            for state_index in range(state_count)
        ]
        loss_parameters: dict[str, Any] = {"loss_type": loss_type}
    else:
        value_bound = 2 + 2 * difficulty
        state_values = sorted(rng.sample(range(-value_bound, value_bound + 1), state_count))
        action_values = sorted(rng.sample(range(-value_bound, value_bound + 1), action_count))
        if loss_type == "quadratic":
            losses = [
                [Fraction((state - action) ** 2) for action in action_values]
                for state in state_values
            ]
        else:
            losses = [
                [Fraction(abs(state - action)) for action in action_values]
                for state in state_values
            ]
        loss_parameters = {
            "loss_type": loss_type,
            "state_values": state_values,
            "action_values": action_values,
        }

    return {
        "states": states,
        "actions": actions,
        "prior_weights": prior_weights,
        "likelihoods": likelihoods,
        "observed": observed,
        "loss_table": [[fraction_text(value) for value in row] for row in losses],
        **loss_parameters,
    }


def _bayes_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "bayes_decision",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_BAYES_FIELDS),
        },
    }


def _bayes_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    states = inputs["states"]
    actions = inputs["actions"]
    prior_weights = inputs["prior_weights"]
    likelihoods = inputs["likelihoods"]
    observed = inputs["observed"]
    loss_table = inputs["loss_table"]
    observation_count = len(likelihoods[0])
    loss_type = inputs.get("loss_type")
    if loss_type == "quadratic":
        loss_rule = (
            "The loss is quadratic: state "
            + ", ".join(
                f"{state} has value {value}"
                for state, value in zip(states, inputs["state_values"], strict=True)
            )
            + ", and action "
            + ", ".join(
                f"{action} has decision value {value}"
                for action, value in zip(actions, inputs["action_values"], strict=True)
            )
            + ", with L(state, action) = (state_value - action_value)^2. "
        )
    elif loss_type == "absolute":
        loss_rule = (
            "The loss is absolute: state "
            + ", ".join(
                f"{state} has value {value}"
                for state, value in zip(states, inputs["state_values"], strict=True)
            )
            + ", and action "
            + ", ".join(
                f"{action} has decision value {value}"
                for action, value in zip(actions, inputs["action_values"], strict=True)
            )
            + ", with L(state, action) = |state_value - action_value|. "
        )
    elif loss_type == "zero_one":
        loss_rule = (
            "The loss is 0-1 loss: L(s_i, a_j) = 0 when i = j and 1 otherwise, "
            "using the displayed state and action orders. "
        )
    else:
        loss_rule = ""

    prior_text = ", ".join(
        f"{state}: {weight}" for state, weight in zip(states, prior_weights, strict=True)
    )
    likelihood_header = ", ".join(f"o{index}" for index in range(observation_count))
    likelihood_rows = "; ".join(
        f"{state}: " + ", ".join(str(value) for value in row)
        for state, row in zip(states, likelihoods, strict=True)
    )
    action_header = ", ".join(actions)
    loss_rows = "; ".join(
        f"{state}: " + ", ".join(row) for state, row in zip(states, loss_table, strict=True)
    )
    if word:
        opening = (
            "A physician must select a treatment after receiving one diagnostic "
            f"test result. The possible conditions are {', '.join(states)}, and "
            f"the available treatments are {', '.join(actions)}. Before the test, "
            f"the condition weights are {prior_text}. For test outcomes "
            f"{likelihood_header}, the likelihoods P(outcome | condition) are "
            f"given by rows in condition order as {likelihood_rows}. The observed "
            f"outcome index is {observed} (outcome o{observed}). The loss table, "
            f"with rows in condition order and columns in the treatment order "
            f"{action_header}, is {loss_rows}. "
        )
    else:
        opening = (
            "Let the finite state space be "
            f"({', '.join(states)}) and the finite action space be "
            f"({', '.join(actions)}), each in the stated order. The positive "
            f"integer prior weights are {prior_text}. The likelihood matrix has "
            "rows indexed by states and columns indexed by observations "
            f"{likelihood_header}: {likelihood_rows}. The observed index is "
            f"{observed}. The loss matrix L(state, action) has rows in state "
            f"order and columns in action order {action_header}: {loss_rows}. "
        )
    return opening + loss_rule + _BAYES_OUTPUT


def _identity_matrix(size: int) -> list[list[Fraction]]:
    return [[Fraction(1 if row == column else 0) for column in range(size)] for row in range(size)]


def _matrix_multiply(
    left: Sequence[Sequence[Fraction]],
    right: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    size = len(left)
    inner = len(right)
    columns = len(right[0])
    return [
        [
            sum(
                (left[row][index] * right[index][column] for index in range(inner)),
                Fraction(0),
            )
            for column in range(columns)
        ]
        for row in range(size)
    ]


def _matrix_vector_multiply(
    matrix: Sequence[Sequence[Fraction]],
    vector: Sequence[Fraction],
) -> list[Fraction]:
    return [
        sum((value * vector[index] for index, value in enumerate(row)), Fraction(0))
        for row in matrix
    ]


def _row_vector_matrix_multiply(
    vector: Sequence[Fraction],
    matrix: Sequence[Sequence[Fraction]],
) -> list[Fraction]:
    size = len(matrix[0])
    return [
        sum(
            (vector[index] * matrix[index][column] for index in range(len(vector))),
            Fraction(0),
        )
        for column in range(size)
    ]


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _inverse_matrix(
    matrix: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]] | None:
    size = len(matrix)
    augmented = [
        [Fraction(value) for value in row]
        + [Fraction(1 if row_index == column else 0) for column in range(size)]
        for row_index, row in enumerate(matrix)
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
    return [row[size:] for row in augmented]


def _characteristic_and_adjugate(
    matrix: Sequence[Sequence[Fraction]],
) -> tuple[list[Fraction], list[list[list[Fraction]]]]:
    """Faddeev-LeVerrier characteristic coefficients and adjugate matrices."""

    size = len(matrix)
    identity = _identity_matrix(size)
    current = identity
    descending = [Fraction(1)]
    adjugate_matrices = [identity]
    for step in range(1, size + 1):
        product = _matrix_multiply(matrix, current)
        trace = sum((product[index][index] for index in range(size)), Fraction(0))
        coefficient = trace / step
        current = [
            [
                product[row][column] - (coefficient if row == column else Fraction(0))
                for column in range(size)
            ]
            for row in range(size)
        ]
        descending.append(-coefficient)
        if step < size:
            adjugate_matrices.append(current)
    if any(value != 0 for row in current for value in row):
        raise ValueError("Faddeev-LeVerrier recurrence did not terminate")
    return list(reversed(descending)), adjugate_matrices


def _control_solution(
    matrix_a: Sequence[Sequence[int]],
    matrix_b: Sequence[Sequence[int]],
    matrix_c: Sequence[Sequence[int]],
    feedthrough: int,
    markov_steps: int,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    size = len(matrix_a)
    a_values = [[Fraction(value) for value in row] for row in matrix_a]
    b_values = [Fraction(row[0]) for row in matrix_b]
    c_values = [Fraction(value) for value in matrix_c[0]]
    d_value = Fraction(feedthrough)

    denominator, adjugate_matrices = _characteristic_and_adjugate(a_values)
    resolvent_numerator = [Fraction(0) for _ in range(size)]
    for power in range(size):
        adjugate_matrix = adjugate_matrices[size - 1 - power]
        resolvent_numerator[power] = _dot(
            c_values,
            _matrix_vector_multiply(adjugate_matrix, b_values),
        )
    numerator = [d_value * coefficient for coefficient in denominator]
    for power, coefficient in enumerate(resolvent_numerator):
        numerator[power] += coefficient

    markov_parameters = [d_value]
    state = list(b_values)
    for _ in range(markov_steps):
        markov_parameters.append(_dot(c_values, state))
        state = _matrix_vector_multiply(a_values, state)

    identity = _identity_matrix(size)
    shifted = [
        [identity[row][column] - a_values[row][column] for column in range(size)]
        for row in range(size)
    ]
    inverse_shifted = _inverse_matrix(shifted)
    if inverse_shifted is None:
        dc_gain: Fraction | None = None
    else:
        dc_gain = d_value + _dot(
            c_values,
            _matrix_vector_multiply(inverse_shifted, b_values),
        )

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
            invertible=inverse_shifted is not None,
            dc_gain=dc_gain_text,
        ),
    )
    return answer, steps


def _random_matrix(
    rng: random.Random,
    rows: int,
    columns: int,
    bound: int,
) -> list[list[int]]:
    return [[rng.randint(-bound, bound) for _ in range(columns)] for _ in range(rows)]


def _control_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    max_size = 1 + (difficulty - 1) * 3 // 9
    min_size = max(1, max_size - 1)
    size = rng.randint(min_size, max_size)
    entry_bound = 1 + difficulty // 3

    matrix_a = _random_matrix(rng, size, size, entry_bound)
    for _ in range(64):
        identity = _identity_matrix(size)
        shifted = [
            [identity[row][column] - matrix_a[row][column] for column in range(size)]
            for row in range(size)
        ]
        if _inverse_matrix(shifted) is not None:
            break
        matrix_a = _random_matrix(rng, size, size, entry_bound)
    else:
        matrix_a = [[0 for _ in range(size)] for _ in range(size)]

    matrix_b = _random_matrix(rng, size, 1, entry_bound)
    matrix_c = _random_matrix(rng, 1, size, entry_bound)
    if not any(row[0] for row in matrix_b):
        matrix_b[rng.randrange(size)][0] = rng.choice(
            [value for value in range(-entry_bound, entry_bound + 1) if value != 0]
        )
    if not any(matrix_c[0]):
        matrix_c[0][rng.randrange(size)] = rng.choice(
            [value for value in range(-entry_bound, entry_bound + 1) if value != 0]
        )
    feedthrough = rng.randint(-entry_bound, entry_bound)
    markov_steps = rng.randint(1, 1 + difficulty)
    return {
        "A": matrix_a,
        "B": matrix_b,
        "C": matrix_c,
        "D": feedthrough,
        "markov_steps": markov_steps,
    }


def _control_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "discrete_control",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_CONTROL_FIELDS),
        },
    }


def _matrix_text(matrix: Sequence[Sequence[int]]) -> str:
    return "[" + "; ".join(" ".join(str(value) for value in row) for row in matrix) + "]"


def _control_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    matrix_a = inputs["A"]
    matrix_b = inputs["B"]
    matrix_c = inputs["C"]
    feedthrough = inputs["D"]
    markov_steps = inputs["markov_steps"]
    if word:
        opening = (
            "A digital controller uses the linear state-space model "
            "x_(t+1) = A x_t + B u_t, y_t = C x_t + D u_t. Its matrices, "
            "written with semicolon-separated rows, are "
            f"A = {_matrix_text(matrix_a)}, B = {_matrix_text(matrix_b)}, "
            f"C = {_matrix_text(matrix_c)}, and D = {feedthrough}. Use "
            f"K = {markov_steps} for the Markov-parameter list. Determine the "
            "pulse-transfer data exactly, without cancelling the characteristic "
            "polynomial. "
        )
    else:
        opening = (
            "Consider the discrete-time linear system x_(t+1) = A x_t + B u_t, "
            "y_t = C x_t + D u_t, with "
            f"A = {_matrix_text(matrix_a)}, B = {_matrix_text(matrix_b)}, "
            f"C = {_matrix_text(matrix_c)}, and D = {feedthrough}. Set "
            f"K = {markov_steps}. "
        )
    return opening + _CONTROL_OUTPUT


@register_generator
class ConcentrationBoundGenerator(L3SpecGenerator):
    generator_id = "msc60_concentration_bound_v1"
    verifier_id = "msc60_concentration_bound_verifier_v1"
    msc_codes = ("60F10",)
    msc_primary = "60"
    branch_name = "concentration_bound"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc60_concentration_bound_family"
    seed_scope = "msc60_concentration_bound_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _concentration_inputs(rng, difficulty)
        spec = _concentration_spec(inputs)
        answer, steps = _concentration_solution(
            inputs["outcomes"],
            inputs["a"],
            Fraction(inputs["k"]),
        )
        structure_key = "concentration_bound:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _concentration_prompt(spec, word=False)


@register_generator
class ConcentrationBoundWordProblemGenerator(ConcentrationBoundGenerator):
    generator_id = "msc60_concentration_bound_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _concentration_prompt(spec, word=True)


@register_generator
class BayesDecisionGenerator(L3SpecGenerator):
    generator_id = "msc62_bayes_decision_v1"
    verifier_id = "msc62_bayes_decision_verifier_v1"
    msc_codes = ("62C10",)
    msc_primary = "62"
    branch_name = "bayes_decision"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc62_bayes_decision_family"
    seed_scope = "msc62_bayes_decision_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _bayes_inputs(rng, difficulty)
        spec = _bayes_spec(inputs)
        losses = [[Fraction(value) for value in row] for row in inputs["loss_table"]]
        answer, steps = _bayes_solution(
            inputs["states"],
            inputs["actions"],
            inputs["prior_weights"],
            inputs["likelihoods"],
            inputs["observed"],
            losses,
        )
        structure_key = "bayes_decision:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _bayes_prompt(spec, word=False)


@register_generator
class BayesDecisionWordProblemGenerator(BayesDecisionGenerator):
    generator_id = "msc62_bayes_decision_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _bayes_prompt(spec, word=True)


@register_generator
class DiscreteControlGenerator(L3SpecGenerator):
    generator_id = "msc93_discrete_control_v1"
    verifier_id = "msc93_discrete_control_verifier_v1"
    msc_codes = ("93C55",)
    msc_primary = "93"
    branch_name = "discrete_control"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc93_discrete_control_family"
    seed_scope = "msc93_discrete_control_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _control_inputs(rng, difficulty)
        spec = _control_spec(inputs)
        answer, steps = _control_solution(
            inputs["A"],
            inputs["B"],
            inputs["C"],
            inputs["D"],
            inputs["markov_steps"],
        )
        structure_key = "discrete_control:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _control_prompt(spec, word=False)


@register_generator
class DiscreteControlWordProblemGenerator(DiscreteControlGenerator):
    generator_id = "msc93_discrete_control_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _control_prompt(spec, word=True)
