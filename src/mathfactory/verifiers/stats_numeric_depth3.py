from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_MAX_OBSERVATIONS = 30
_MAX_VARIABLES = 3
_MAX_OBSERVATION_VALUE = 100

_MAX_ODE_DEGREE = 6
_MAX_ODE_COEFFICIENT = 100
_MAX_COEFFICIENT_DENOMINATOR = 24
_MAX_ODE_A = 20
_MAX_ODE_STEPS = 10
_MAX_STEP_PART = 24


def _spec_inputs(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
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


def _parse_observations(
    spec: Mapping[str, Any],
) -> tuple[int, int, list[list[int]]]:
    inputs = _spec_inputs(spec, "multivariate_statistics")
    count = _bounded_int(
        inputs.get("n"),
        label="n",
        minimum=3,
        maximum=_MAX_OBSERVATIONS,
    )
    dimension = _bounded_int(
        inputs.get("d"),
        label="d",
        minimum=2,
        maximum=_MAX_VARIABLES,
    )
    raw_observations = inputs.get("observations")
    if not isinstance(raw_observations, list) or len(raw_observations) != count:
        raise CandidateParseError("observations must contain exactly n rows")
    observations: list[list[int]] = []
    for row_index, raw_row in enumerate(raw_observations):
        if not isinstance(raw_row, list) or len(raw_row) != dimension:
            raise CandidateParseError(f"observation row {row_index} must contain exactly d values")
        row: list[int] = []
        for column_index, value in enumerate(raw_row):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or abs(value) > _MAX_OBSERVATION_VALUE
            ):
                raise CandidateParseError(
                    f"observation[{row_index}][{column_index}] must be an integer "
                    f"with absolute value at most {_MAX_OBSERVATION_VALUE}"
                )
            row.append(value)
        observations.append(row)
    return count, dimension, observations


def _multivariate_stats_derivation(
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


def _parse_ode_inputs(
    spec: Mapping[str, Any],
) -> tuple[list[Fraction], int, Fraction, int]:
    inputs = _spec_inputs(spec, "numerical_ode")
    raw_q = inputs.get("q_coefficients")
    if not isinstance(raw_q, list) or not 1 <= len(raw_q) <= _MAX_ODE_DEGREE + 1:
        raise CandidateParseError(
            f"q_coefficients must have between 1 and {_MAX_ODE_DEGREE + 1} entries"
        )
    q_coefficients: list[Fraction] = []
    for index, value in enumerate(raw_q):
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise CandidateParseError(f"q_coefficients[{index}] must be exact")
        if isinstance(value, str) and len(value) > 64:
            raise CandidateParseError(f"q_coefficients[{index}] is too long")
        coefficient = fraction_value(value, label=f"q_coefficients[{index}]")
        if (
            abs(coefficient) > _MAX_ODE_COEFFICIENT
            or coefficient.denominator > _MAX_COEFFICIENT_DENOMINATOR
        ):
            raise CandidateParseError(f"q_coefficients[{index}] is outside the supported range")
        q_coefficients.append(coefficient)

    a_value = _bounded_int(
        inputs.get("a"),
        label="a",
        minimum=-_MAX_ODE_A,
        maximum=_MAX_ODE_A,
    )

    raw_step = inputs.get("h")
    if isinstance(raw_step, bool) or not isinstance(raw_step, (int, str)):
        raise CandidateParseError("h must be a positive exact rational")
    if isinstance(raw_step, str) and len(raw_step) > 64:
        raise CandidateParseError("h is too long")
    step = fraction_value(raw_step, label="h")
    if step <= 0 or step.numerator > _MAX_STEP_PART or step.denominator > _MAX_STEP_PART:
        raise CandidateParseError("h is outside the supported positive range")

    steps_count = _bounded_int(
        inputs.get("n"),
        label="n",
        minimum=1,
        maximum=_MAX_ODE_STEPS,
    )
    return q_coefficients, a_value, step, steps_count


def _numerical_ode_derivation(
    q_coefficients: Sequence[Fraction],
    a_value: int,
    step: Fraction,
    steps_count: int,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    degree = len(q_coefficients) - 1
    b_coefficients: list[Fraction] = []
    for power in range(degree + 1):
        derivative = (power + 1) * q_coefficients[power + 1] if power < degree else Fraction(0)
        b_coefficients.append(derivative - a_value * q_coefficients[power])

    # Independently verify that the constructed b satisfies q' = a*q + b.
    for power in range(degree + 1):
        derivative = (power + 1) * q_coefficients[power + 1] if power < degree else Fraction(0)
        if derivative != a_value * q_coefficients[power] + b_coefficients[power]:
            raise CandidateParseError("polynomial coefficients do not solve the ODE")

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


@register_verifier
class MultivariateStatsVerifier(L3SpecVerifierBase):
    verifier_id = "msc62_multivariate_stats_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        _, _, observations = _parse_observations(spec)
        return _multivariate_stats_derivation(observations)


@register_verifier
class NumericalODEVerifier(L3SpecVerifierBase):
    verifier_id = "msc65_numerical_ode_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        q_coefficients, a_value, step, steps_count = _parse_ode_inputs(spec)
        return _numerical_ode_derivation(
            q_coefficients,
            a_value,
            step,
            steps_count,
        )
