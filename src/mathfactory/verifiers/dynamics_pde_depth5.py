from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_MAX_LYAPUNOV_A_ENTRY = 32_768
_MAX_LYAPUNOV_Q_ENTRY = 4_000_000
_MAX_TRANSPORT_G_DEGREE = 8
_MAX_TRANSPORT_F_X_DEGREE = 6
_MAX_TRANSPORT_F_T_DEGREE = 6
_MAX_TRANSPORT_F_TERMS = 32
_MAX_TRANSPORT_POINTS = 12
_MAX_TRANSPORT_PARAMETER_NUMERATOR = 4096
_MAX_TRANSPORT_PARAMETER_DENOMINATOR = 256
_MAX_TRANSPORT_OUTPUT_TERMS = 192
_MAX_INTERVAL_STEPS = 64
_MAX_INTERVAL_PARAMETER_NUMERATOR = 1024
_MAX_INTERVAL_PARAMETER_DENOMINATOR = 4096
_MAX_INTERVAL_VALUE_BITS = 12_000


def _require_spec(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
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
    elif isinstance(value, str):
        parsed = fraction_value(value, label=label)
    else:
        raise CandidateParseError(f"{label} must be an exact rational")
    if abs(parsed.numerator) > numerator_bound:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= parsed.denominator <= denominator_bound:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    return parsed


def _text(value: Fraction) -> str:
    return fraction_text(value)


def _matrix_text(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[_text(value) for value in row] for row in matrix]


def _parse_int_matrix(
    value: object,
    *,
    label: str,
    entry_bound: int,
) -> list[list[int]]:
    if not isinstance(value, list) or len(value) != 2:
        raise CandidateParseError(f"{label} must be a 2 by 2 integer matrix")
    matrix: list[list[int]] = []
    for row_index, raw_row in enumerate(value):
        if not isinstance(raw_row, list) or len(raw_row) != 2:
            raise CandidateParseError(f"{label}[{row_index}] must have two entries")
        matrix.append(
            [
                _integer(
                    entry,
                    label=f"{label}[{row_index}][{column_index}]",
                    minimum=-entry_bound,
                    maximum=entry_bound,
                )
                for column_index, entry in enumerate(raw_row)
            ]
        )
    return matrix


def _solve_three_equations(
    coefficients: list[list[Fraction]],
    rhs: list[Fraction],
) -> list[Fraction]:
    augmented = [
        [coefficients[row][column] for column in range(3)] + [rhs[row]] for row in range(3)
    ]
    for column in range(3):
        pivot = next(
            (row for row in range(column, 3) if augmented[row][column] != 0),
            None,
        )
        if pivot is None:
            raise CandidateParseError("Lyapunov linear system has no unique solution")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [entry / pivot_value for entry in augmented[column]]
        for row in range(3):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(
                        augmented[row],
                        augmented[column],
                        strict=True,
                    )
                ]
    return [augmented[row][3] for row in range(3)]


@register_verifier
class LyapunovStabilityVerifier(L3SpecVerifierBase):
    verifier_id = "msc34_lyapunov_stability_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "lyapunov_stability")
        a_matrix = _parse_int_matrix(
            inputs.get("A"),
            label="A",
            entry_bound=_MAX_LYAPUNOV_A_ENTRY,
        )
        q_matrix = _parse_int_matrix(
            inputs.get("Q"),
            label="Q",
            entry_bound=_MAX_LYAPUNOV_Q_ENTRY,
        )
        a00, a01 = a_matrix[0]
        a10, a11 = a_matrix[1]
        q00, q01 = q_matrix[0]
        q10, q11 = q_matrix[1]
        if a00 + a11 >= 0 or a00 * a11 - a01 * a10 <= 0:
            raise CandidateParseError("A is not Hurwitz")
        if q01 != q10:
            raise CandidateParseError("Q must be symmetric")
        if q00 <= 0 or q00 * q11 - q01 * q10 <= 0:
            raise CandidateParseError("Q must be positive definite")

        a_values = [[Fraction(value) for value in row] for row in a_matrix]
        q_values = [[Fraction(value) for value in row] for row in q_matrix]
        aa, ab = a_values[0]
        ac, ad = a_values[1]
        coefficients = [
            [2 * aa, 2 * ac, Fraction(0)],
            [ab, aa + ad, ac],
            [Fraction(0), 2 * ab, 2 * ad],
        ]
        rhs = [-q_values[0][0], -q_values[0][1], -q_values[1][1]]
        p11, p12, p22 = _solve_three_equations(coefficients, rhs)
        p_matrix = [[p11, p12], [p12, p22]]
        determinant = p11 * p22 - p12 * p12
        if p11 <= 0 or determinant <= 0:
            raise CandidateParseError("the solved P is not positive definite")

        a_transpose = [[a_values[column][row] for column in range(2)] for row in range(2)]
        left = [
            [
                sum((a_transpose[row][k] * p_matrix[k][column] for k in range(2)), Fraction(0))
                for column in range(2)
            ]
            for row in range(2)
        ]
        right = [
            [
                sum((p_matrix[row][k] * a_values[k][column] for k in range(2)), Fraction(0))
                for column in range(2)
            ]
            for row in range(2)
        ]
        residual = [
            [left[row][column] + right[row][column] + q_values[row][column] for column in range(2)]
            for row in range(2)
        ]
        if any(value != 0 for row in residual for value in row):
            raise CandidateParseError("Lyapunov residual is not zero")
        minors = [_text(p11), _text(determinant)]
        zero_matrix = [["0", "0"], ["0", "0"]]
        answer = {
            "P": _matrix_text(p_matrix),
            "symmetry": True,
            "positive_definite": True,
            "sylvester_minors": minors,
            "lyapunov_residual": zero_matrix,
        }
        steps = (
            step_text(
                "lyapunov_linear_system",
                coefficient_matrix=_matrix_text(coefficients),
                rhs=[_text(value) for value in rhs],
                solution=[_text(p11), _text(p12), _text(p22)],
            ),
            step_text(
                "symmetry_sylvester",
                symmetry=True,
                positive_definite=True,
                sylvester_minors=minors,
            ),
            step_text("residual_check", lyapunov_residual=zero_matrix),
        )
        return answer, steps


Poly = dict[tuple[int, int], Fraction]


def _clean(terms: Poly) -> Poly:
    return {powers: coefficient for powers, coefficient in terms.items() if coefficient}


def _terms_json(terms: Poly) -> list[list[object]]:
    return [
        [_text(terms[powers]), [powers[0], powers[1]]] for powers in sorted(terms) if terms[powers]
    ]


def _parse_g(value: object) -> list[Fraction]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_TRANSPORT_G_DEGREE + 1:
        raise CandidateParseError("g must be a bounded ascending coefficient list")
    return [
        _fraction(value, label=f"g[{index}]", numerator_bound=100_000, denominator_bound=1000)
        for index, value in enumerate(value)
    ]


def _parse_f_terms(value: object) -> Poly:
    if not isinstance(value, list) or len(value) > _MAX_TRANSPORT_F_TERMS:
        raise CandidateParseError("f_terms must be a bounded term list")
    terms: Poly = {}
    for index, raw_term in enumerate(value):
        if not isinstance(raw_term, list) or len(raw_term) != 2:
            raise CandidateParseError(f"f_terms[{index}] must be [coefficient, powers]")
        coefficient = _fraction(
            raw_term[0],
            label=f"f_terms[{index}] coefficient",
            numerator_bound=100_000,
            denominator_bound=1000,
        )
        raw_powers = raw_term[1]
        if not isinstance(raw_powers, list) or len(raw_powers) != 2:
            raise CandidateParseError(f"f_terms[{index}] powers must be a pair")
        x_power = _integer(
            raw_powers[0],
            label=f"f_terms[{index}] x power",
            minimum=0,
            maximum=_MAX_TRANSPORT_F_X_DEGREE,
        )
        t_power = _integer(
            raw_powers[1],
            label=f"f_terms[{index}] t power",
            minimum=0,
            maximum=_MAX_TRANSPORT_F_T_DEGREE,
        )
        powers = (x_power, t_power)
        terms[powers] = terms.get(powers, Fraction(0)) + coefficient
    return _clean(terms)


def _parse_points(value: object) -> list[tuple[Fraction, Fraction]]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_TRANSPORT_POINTS:
        raise CandidateParseError("evaluation_points must be a bounded point list")
    points: list[tuple[Fraction, Fraction]] = []
    for index, raw_point in enumerate(value):
        if not isinstance(raw_point, list) or len(raw_point) != 2:
            raise CandidateParseError(f"evaluation_points[{index}] must be a pair")
        x_value = _fraction(
            raw_point[0],
            label=f"evaluation_points[{index}].x",
            numerator_bound=100_000,
            denominator_bound=1000,
        )
        t_value = _fraction(
            raw_point[1],
            label=f"evaluation_points[{index}].t",
            numerator_bound=100_000,
            denominator_bound=1000,
        )
        points.append((x_value, t_value))
    return points


def _build_characteristic_solution(
    c_value: Fraction,
    g_coefficients: list[Fraction],
    f_terms: Poly,
) -> Poly:
    solution: Poly = {}
    for degree, coefficient in enumerate(g_coefficients):
        for x_power in range(degree + 1):
            t_power = degree - x_power
            shift_sign = Fraction(1 if t_power % 2 == 0 else -1)
            contribution = (
                coefficient * math.comb(degree, x_power) * (c_value**t_power) * shift_sign
            )
            key = (x_power, t_power)
            solution[key] = solution.get(key, Fraction(0)) + contribution
    for (x_power, t_power), coefficient in f_terms.items():
        for x_shift in range(x_power + 1):
            sign = Fraction(-1 if x_shift % 2 else 1)
            beta = Fraction(
                math.factorial(t_power) * math.factorial(x_shift),
                math.factorial(t_power + x_shift + 1),
            )
            contribution = (
                coefficient * math.comb(x_power, x_shift) * (c_value**x_shift) * sign * beta
            )
            key = (x_power - x_shift, t_power + x_shift + 1)
            solution[key] = solution.get(key, Fraction(0)) + contribution
    solution = _clean(solution)
    if len(solution) > _MAX_TRANSPORT_OUTPUT_TERMS:
        raise CandidateParseError("transport solution has too many terms")
    if any(x_power > _MAX_TRANSPORT_G_DEGREE for x_power, _ in solution):
        raise CandidateParseError("transport solution x degree is too large")
    if any(
        t_power > _MAX_TRANSPORT_F_T_DEGREE + _MAX_TRANSPORT_F_X_DEGREE + 1
        for _, t_power in solution
    ):
        raise CandidateParseError("transport solution t degree is too large")
    return solution


def _pde_residual(solution: Poly, c_value: Fraction, f_terms: Poly) -> Poly:
    residual: Poly = {}
    for (x_power, t_power), coefficient in solution.items():
        if t_power:
            key = (x_power, t_power - 1)
            residual[key] = residual.get(key, Fraction(0)) + t_power * coefficient
        if x_power:
            key = (x_power - 1, t_power)
            residual[key] = residual.get(key, Fraction(0)) + c_value * x_power * coefficient
    for powers, coefficient in f_terms.items():
        residual[powers] = residual.get(powers, Fraction(0)) - coefficient
    return _clean(residual)


def _initial_residual(solution: Poly, g_coefficients: list[Fraction]) -> Poly:
    difference: Poly = {}
    for (x_power, t_power), coefficient in solution.items():
        if t_power == 0:
            key = (x_power, 0)
            difference[key] = difference.get(key, Fraction(0)) + coefficient
    for x_power, coefficient in enumerate(g_coefficients):
        key = (x_power, 0)
        difference[key] = difference.get(key, Fraction(0)) - coefficient
    return _clean(difference)


def _evaluate(solution: Poly, x_value: Fraction, t_value: Fraction) -> Fraction:
    total = Fraction(0)
    for (x_power, t_power), coefficient in solution.items():
        total += coefficient * (x_value**x_power) * (t_value**t_power)
    return total


@register_verifier
class TransportPdeVerifier(L3SpecVerifierBase):
    verifier_id = "msc35_transport_pde_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "transport_pde")
        c_value = _fraction(
            inputs.get("c"),
            label="c",
            numerator_bound=_MAX_TRANSPORT_PARAMETER_NUMERATOR,
            denominator_bound=_MAX_TRANSPORT_PARAMETER_DENOMINATOR,
        )
        g_coefficients = _parse_g(inputs.get("g"))
        f_terms = _parse_f_terms(inputs.get("f_terms"))
        evaluation_points = _parse_points(inputs.get("evaluation_points"))
        solution = _build_characteristic_solution(c_value, g_coefficients, f_terms)
        residual = _pde_residual(solution, c_value, f_terms)
        initial = _initial_residual(solution, g_coefficients)
        if residual:
            raise CandidateParseError("characteristic solution has nonzero PDE residual")
        if initial:
            raise CandidateParseError("characteristic solution misses the initial condition")
        evaluations = [
            _text(_evaluate(solution, x_value, t_value)) for x_value, t_value in evaluation_points
        ]
        answer = {
            "solution_terms": _terms_json(solution),
            "residual_terms": [],
            "initial_terms": [],
            "evaluations": evaluations,
        }
        steps = (
            step_text("characteristic_solution", solution_terms=_terms_json(solution)),
            step_text(
                "residual_initial_checks",
                residual_terms=[],
                initial_terms=[],
            ),
            step_text("point_evaluations", evaluations=evaluations),
        )
        return answer, steps


def _next_value(map_type: str, parameter: Fraction, x_value: Fraction) -> Fraction:
    if map_type == "tent":
        if x_value <= Fraction(1, 2):
            return parameter * x_value
        return parameter * (1 - x_value)
    return parameter * x_value * (1 - x_value)


def _derivative_value(map_type: str, parameter: Fraction, x_value: Fraction) -> Fraction:
    if map_type == "tent":
        return parameter if x_value <= Fraction(1, 2) else -parameter
    return parameter * (1 - 2 * x_value)


def _check_value_size(value: Fraction, *, label: str) -> None:
    if (
        abs(value.numerator).bit_length() > _MAX_INTERVAL_VALUE_BITS
        or value.denominator.bit_length() > _MAX_INTERVAL_VALUE_BITS
    ):
        raise CandidateParseError(f"{label} exceeds the exact-value budget")


@register_verifier
class IntervalMapVerifier(L3SpecVerifierBase):
    verifier_id = "msc37_interval_map_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "interval_map")
        map_type = inputs.get("map_type")
        if map_type not in ("tent", "quadratic"):
            raise CandidateParseError("map_type must be tent or quadratic")
        parameter = _fraction(
            inputs.get("r"),
            label="r",
            numerator_bound=_MAX_INTERVAL_PARAMETER_NUMERATOR,
            denominator_bound=_MAX_INTERVAL_PARAMETER_DENOMINATOR,
        )
        x0 = _fraction(
            inputs.get("x0"),
            label="x0",
            numerator_bound=_MAX_INTERVAL_PARAMETER_NUMERATOR,
            denominator_bound=_MAX_INTERVAL_PARAMETER_DENOMINATOR,
        )
        steps = _integer(
            inputs.get("steps"),
            label="steps",
            minimum=1,
            maximum=_MAX_INTERVAL_STEPS,
        )
        if map_type == "tent":
            if parameter > 2:
                raise CandidateParseError("tent parameter must satisfy r <= 2")
            if not 0 <= x0 <= 1:
                raise CandidateParseError("tent initial state must lie in [0,1]")

        orbit = [x0]
        derivative_factors: list[Fraction] = []
        seen: dict[Fraction, int] = {x0: 0}
        periodic_start: int | None = None
        period: int | None = None
        for index in range(1, steps + 1):
            current = orbit[-1]
            _check_value_size(current, label=f"x_{index - 1}")
            derivative_factors.append(_derivative_value(map_type, parameter, current))
            next_value = _next_value(map_type, parameter, current)
            _check_value_size(next_value, label=f"x_{index}")
            orbit.append(next_value)
            if periodic_start is None and next_value in seen:
                periodic_start = seen[next_value]
                period = index - periodic_start
            elif next_value not in seen:
                seen[next_value] = index
        multiplier: Fraction | None = None
        if periodic_start is not None and period is not None:
            multiplier = Fraction(1)
            for factor in derivative_factors[periodic_start : periodic_start + period]:
                multiplier *= factor
        answer = {
            "orbit": [_text(value) for value in orbit],
            "periodic_start": periodic_start,
            "period": period,
            "multiplier": None if multiplier is None else _text(multiplier),
            "derivative_factors": [_text(value) for value in derivative_factors],
        }
        steps_text = (
            step_text("orbit_iteration", orbit=answer["orbit"]),
            step_text(
                "periodic_detection",
                periodic_start=periodic_start,
                period=period,
            ),
            step_text(
                "orbit_multiplier",
                derivative_factors=answer["derivative_factors"],
                multiplier=answer["multiplier"],
            ),
        )
        return answer, steps_text


# Explicit aliases make the step-only verification level available to callers.
__all__ = [
    "IntervalMapVerifier",
    "LyapunovStabilityVerifier",
    "TransportPDEVerifier",
    "TransportPdeVerifier",
]

TransportPDEVerifier = TransportPdeVerifier
