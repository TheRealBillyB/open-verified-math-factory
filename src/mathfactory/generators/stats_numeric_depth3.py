from __future__ import annotations

import random
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_MULTIVARIATE_STATS_FIELDS = [
    "mean_vector",
    "covariance_matrix",
    "r_squared_matrix",
    "total_variance",
]

_NUMERICAL_ODE_FIELDS = [
    "q_coefficients",
    "b_coefficients",
    "euler_trajectory",
    "heun_trajectory",
    "exact_trajectory",
    "euler_global_error",
    "heun_global_error",
]


def _vector_text(values: Sequence[Fraction]) -> list[str]:
    return [fraction_text(value) for value in values]


def _matrix_text(matrix: Sequence[Sequence[Fraction]]) -> list[list[str]]:
    return [_vector_text(row) for row in matrix]


def _coefficient_json(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _coefficient_list_json(values: Sequence[Fraction]) -> list[int | str]:
    return [_coefficient_json(value) for value in values]


def _polynomial_value(coefficients: Sequence[Fraction], point: Fraction) -> Fraction:
    value = Fraction(0)
    for coefficient in reversed(coefficients):
        value = value * point + coefficient
    return value


def _multivariate_stats_solution(
    observations: Sequence[Sequence[int]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    count = len(observations)
    dimension = len(observations[0])
    means = [
        sum((Fraction(row[column]) for row in observations), Fraction(0)) / count
        for column in range(dimension)
    ]
    centered = [
        [Fraction(value) - means[column] for column, value in enumerate(row)]
        for row in observations
    ]
    corrected_products = [
        [
            sum(
                (centered[row][left] * centered[row][right] for row in range(count)),
                Fraction(0),
            )
            for right in range(dimension)
        ]
        for left in range(dimension)
    ]
    covariance = [[value / (count - 1) for value in row] for row in corrected_products]

    r_squared = [[Fraction(0) for _ in range(dimension)] for _ in range(dimension)]
    for left in range(dimension):
        for right in range(dimension):
            if left == right:
                r_squared[left][right] = Fraction(1)
            elif corrected_products[left][left] == 0 or corrected_products[right][right] == 0:
                r_squared[left][right] = Fraction(0)
            else:
                r_squared[left][right] = corrected_products[left][right] ** 2 / (
                    corrected_products[left][left] * corrected_products[right][right]
                )
    total_variance = sum(
        (covariance[index][index] for index in range(dimension)),
        Fraction(0),
    )

    answer = {
        "mean_vector": _vector_text(means),
        "covariance_matrix": _matrix_text(covariance),
        "r_squared_matrix": _matrix_text(r_squared),
        "total_variance": fraction_text(total_variance),
    }
    steps = (
        step_text("mean_vector", value=_vector_text(means)),
        step_text(
            "centered_products",
            centered=_matrix_text(centered),
            products=_matrix_text(corrected_products),
        ),
        step_text("covariance_matrix", value=_matrix_text(covariance)),
        step_text(
            "correlation_and_variance",
            r_squared_matrix=_matrix_text(r_squared),
            total_variance=fraction_text(total_variance),
        ),
    )
    return answer, steps


def _multivariate_stats_inputs(
    rng: random.Random,
    difficulty: int,
) -> dict[str, Any]:
    count = 3 + (difficulty - 1) * 27 // 9
    dimension = rng.randint(2, 3)
    bound = 3 + 2 * difficulty
    observations = [[rng.randint(-bound, bound) for _ in range(dimension)] for _ in range(count)]

    # Regularly exercise the zero-variance convention without making every
    # generated data set degenerate.
    if rng.randrange(5) == 0:
        constant_column = rng.randrange(dimension)
        constant_value = rng.randint(-bound, bound)
        for row in observations:
            row[constant_column] = constant_value
    if all(len({row[column] for row in observations}) == 1 for column in range(dimension)):
        observations[rng.randrange(count)][rng.randrange(dimension)] += bound + 1

    return {"n": count, "d": dimension, "observations": observations}


def _multivariate_stats_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "multivariate_statistics",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_MULTIVARIATE_STATS_FIELDS),
        },
    }


def _multivariate_stats_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    observations = inputs["observations"]
    if word:
        opening = (
            f"A study records {inputs['d']} numerical measurements on each of "
            f"{inputs['n']} subjects. The observation rows, in subject order, are "
            f"{observations}. Treat these rows as the complete data set. "
        )
    else:
        opening = (
            f"Let X be the {inputs['n']} by {inputs['d']} data matrix whose rows "
            f"are the observations {observations}. Row i is observation i and "
            "column j is variable j. "
        )
    return (
        opening + "For each variable j define the mean xbar_j = (1/n) sum_i x_ij, the "
        "centered values z_ij = x_ij - xbar_j, and the corrected cross-products "
        "S_jk = sum_i z_ij z_ik. The sample covariance matrix C uses the sample "
        "divisor n-1: C_jk = S_jk/(n-1). Define the squared Pearson correlation "
        "matrix R entrywise. Its diagonal is R_jj = 1. For j != k, if S_jj = 0 "
        "or S_kk = 0 then R_jk = 0; otherwise R_jk = S_jk^2/(S_jj*S_kk). "
        "total_variance is the trace sum_j C_jj. Return a JSON object with "
        "exactly the keys mean_vector (the list [xbar_0,...,xbar_(d-1)]), "
        "covariance_matrix (the d by d matrix C), r_squared_matrix (the d by d "
        "matrix R), and total_variance. Write every entry as an exact rational "
        'string such as "3" or "-2/7", never a float.'
    )


def _ode_coefficients(
    q_coefficients: Sequence[Fraction],
    a_value: int,
) -> list[Fraction]:
    degree = len(q_coefficients) - 1
    b_coefficients: list[Fraction] = []
    for power in range(degree + 1):
        derivative = (power + 1) * q_coefficients[power + 1] if power < degree else Fraction(0)
        b_coefficients.append(derivative - a_value * q_coefficients[power])
    return b_coefficients


def _numerical_ode_solution(
    q_input: Sequence[int | str],
    a_value: int,
    step: Fraction,
    steps_count: int,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    q_coefficients = [Fraction(value) for value in q_input]
    b_coefficients = _ode_coefficients(q_coefficients, a_value)
    initial = q_coefficients[0]
    exact_trajectory = [
        _polynomial_value(q_coefficients, step * index) for index in range(steps_count + 1)
    ]

    euler_trajectory = [initial]
    heun_trajectory = [initial]
    for index in range(steps_count):
        time = step * index
        next_time = time + step

        euler_value = euler_trajectory[-1]
        euler_slope = a_value * euler_value + _polynomial_value(b_coefficients, time)
        euler_trajectory.append(euler_value + step * euler_slope)

        heun_value = heun_trajectory[-1]
        start_slope = a_value * heun_value + _polynomial_value(b_coefficients, time)
        predictor = heun_value + step * start_slope
        end_slope = a_value * predictor + _polynomial_value(b_coefficients, next_time)
        heun_trajectory.append(heun_value + step * (start_slope + end_slope) / 2)

    euler_error = abs(euler_trajectory[-1] - exact_trajectory[-1])
    heun_error = abs(heun_trajectory[-1] - exact_trajectory[-1])

    answer = {
        "q_coefficients": _coefficient_list_json(q_coefficients),
        "b_coefficients": _coefficient_list_json(b_coefficients),
        "euler_trajectory": _vector_text(euler_trajectory),
        "heun_trajectory": _vector_text(heun_trajectory),
        "exact_trajectory": _vector_text(exact_trajectory),
        "euler_global_error": fraction_text(euler_error),
        "heun_global_error": fraction_text(heun_error),
    }
    steps = (
        step_text(
            "ode_polynomial",
            a=a_value,
            q_coefficients=_coefficient_list_json(q_coefficients),
            b_coefficients=_coefficient_list_json(b_coefficients),
            y0=_coefficient_json(initial),
            h=fraction_text(step),
            n=steps_count,
        ),
        step_text(
            "euler_recurrence",
            trajectory=_vector_text(euler_trajectory),
        ),
        step_text(
            "heun_recurrence",
            trajectory=_vector_text(heun_trajectory),
        ),
        step_text(
            "exact_and_errors",
            exact_trajectory=_vector_text(exact_trajectory),
            euler_global_error=fraction_text(euler_error),
            heun_global_error=fraction_text(heun_error),
        ),
    )
    return answer, steps


def _numerical_ode_inputs(
    rng: random.Random,
    difficulty: int,
) -> dict[str, Any]:
    degree = 2 + (difficulty - 1) * 4 // 9
    coefficient_bound = 2 + difficulty
    q_coefficients = [rng.randint(-coefficient_bound, coefficient_bound) for _ in range(degree + 1)]
    while q_coefficients[-1] == 0:
        q_coefficients[-1] = rng.randint(-coefficient_bound, coefficient_bound)

    a_bound = 1 + difficulty // 2
    a_value = 0
    while a_value == 0:
        a_value = rng.randint(-a_bound, a_bound)

    step_part_bound = 1 + difficulty // 2
    step = Fraction(
        rng.randint(1, step_part_bound),
        rng.randint(1, step_part_bound),
    )
    maximum_steps = min(10, 2 + difficulty)
    steps_count = rng.randint(1, maximum_steps)
    return {
        "q_coefficients": q_coefficients,
        "a": a_value,
        "h": fraction_text(step),
        "n": steps_count,
    }


def _numerical_ode_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "numerical_ode",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_NUMERICAL_ODE_FIELDS),
        },
    }


def _numerical_ode_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    q_coefficients = inputs["q_coefficients"]
    if word:
        opening = (
            "A quantity y(t) changes according to the linear differential "
            f"equation y' = a*y + b(t), where a = {inputs['a']} and b(t) is a "
            "polynomial. Its exact solution is the polynomial q(t) with "
            f"ascending coefficients {q_coefficients}. Since q' = a*q + b, "
            "the forcing polynomial is b(t) = q'(t) - a*q(t). "
        )
    else:
        opening = (
            "Consider the linear ODE y' = a*y + b(t), with integer "
            f"a = {inputs['a']}. Let q(t) = sum_k q_k*t^k, where the ascending "
            f"coefficient list (q_0,q_1,...,q_d) is {q_coefficients}. q is the "
            "exact solution, so b(t) = q'(t) - a*q(t). "
        )
    return (
        opening + f"Use step h = {inputs['h']}, n = {inputs['n']} steps, and t_j = j*h "
        "for j = 0,...,n. The initial value is y0 = q(0). For explicit Euler, "
        "set E_0 = y0 and E_(j+1) = E_j + h*(a*E_j + b(t_j)). For Heun (RK2), "
        "set H_0 = y0, predictor P_j = H_j + h*(a*H_j + b(t_j)), and "
        "H_(j+1) = H_j + h*((a*H_j + b(t_j)) + (a*P_j + b(t_(j+1))))/2. "
        "The exact trajectory is q(t_j). euler_global_error and "
        "heun_global_error are the absolute errors at the final step, "
        "|E_n - q(t_n)| and |H_n - q(t_n)|. Return a JSON object with exactly "
        "the keys q_coefficients, b_coefficients (both ascending and including "
        "all coefficients through degree d), euler_trajectory "
        "([E_0,...,E_n]), heun_trajectory ([H_0,...,H_n]), exact_trajectory "
        "([q(t_0),...,q(t_n)]), euler_global_error, and heun_global_error. "
        "Write trajectory entries and errors as exact rational strings; "
        "coefficient entries may be integers when integral and otherwise exact "
        "rational strings."
    )


@register_generator
class MultivariateStatsGenerator(L3SpecGenerator):
    generator_id = "msc62_multivariate_stats_v1"
    verifier_id = "msc62_multivariate_stats_verifier_v1"
    msc_codes = ("62H20",)
    msc_primary = "62"
    branch_name = "multivariate_statistics"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc62_multivariate_stats_family"
    seed_scope = "msc62_multivariate_stats_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _multivariate_stats_inputs(rng, difficulty)
        spec = _multivariate_stats_spec(inputs)
        answer, steps = _multivariate_stats_solution(inputs["observations"])
        structure_key = "multivariate_statistics:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _multivariate_stats_prompt(spec, word=False)


@register_generator
class MultivariateStatsWordProblemGenerator(MultivariateStatsGenerator):
    generator_id = "msc62_multivariate_stats_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _multivariate_stats_prompt(spec, word=True)


@register_generator
class NumericalODEGenerator(L3SpecGenerator):
    generator_id = "msc65_numerical_ode_v1"
    verifier_id = "msc65_numerical_ode_verifier_v1"
    msc_codes = ("65L05",)
    msc_primary = "65"
    branch_name = "numerical_ode"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc65_numerical_ode_family"
    seed_scope = "msc65_numerical_ode_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _numerical_ode_inputs(rng, difficulty)
        spec = _numerical_ode_spec(inputs)
        answer, steps = _numerical_ode_solution(
            inputs["q_coefficients"],
            inputs["a"],
            Fraction(inputs["h"]),
            inputs["n"],
        )
        structure_key = "numerical_ode:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _numerical_ode_prompt(spec, word=False)


@register_generator
class NumericalODEWordProblemGenerator(NumericalODEGenerator):
    generator_id = "msc65_numerical_ode_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _numerical_ode_prompt(spec, word=True)
