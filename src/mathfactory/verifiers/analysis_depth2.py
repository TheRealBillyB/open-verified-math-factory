from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_X = sp.Symbol("x")

MAX_STURM_DEGREE = 7
MAX_STURM_COEFFICIENT = 100
MAX_STURM_ENDPOINT = 64
MAX_BVP_DEGREE = 8
MAX_BVP_COEFFICIENT = 100
MAX_BVP_COORDINATE = 20
MAX_BVP_POINT_COUNT = 4
MAX_WAVE_DEGREE = 10
MAX_WAVE_COEFFICIENT = 100
MAX_WAVE_SPEED = 20
MAX_WAVE_POINT = 50


def _require_mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CandidateParseError(f"{label} must be an object")
    return value


def _require_int(
    value: object,
    *,
    label: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise CandidateParseError(f"{label} is below the allowed bound")
    if maximum is not None and value > maximum:
        raise CandidateParseError(f"{label} is above the allowed bound")
    return value


def _require_integer_coefficients(
    value: object,
    *,
    label: str,
    min_length: int,
    max_length: int,
    max_abs_coefficient: int,
    nonzero_leading: bool,
) -> list[int]:
    if not isinstance(value, list) or not min_length <= len(value) <= max_length:
        raise CandidateParseError(f"{label} must be a bounded coefficient list")
    coefficients: list[int] = []
    for coefficient in value:
        fraction = fraction_value(coefficient, label=f"{label} coefficient")
        if fraction.denominator != 1:
            raise CandidateParseError(f"{label} coefficients must be integers")
        integer = int(fraction)
        if abs(integer) > max_abs_coefficient:
            raise CandidateParseError(f"{label} coefficient is above the allowed bound")
        coefficients.append(integer)
    if nonzero_leading and coefficients[-1] == 0:
        raise CandidateParseError(f"{label} must have nonzero leading coefficient")
    return coefficients


def _trim(coefficients: list[Fraction]) -> list[Fraction]:
    values = list(coefficients)
    while values and values[-1] == 0:
        values.pop()
    return values or [Fraction(0)]


def _evaluate(coefficients: list[Fraction], point: int | Fraction) -> Fraction:
    value = Fraction(point)
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = result * value + coefficient
    return result


def _add_polynomials(
    left: list[Fraction],
    right: list[Fraction],
) -> list[Fraction]:
    size = max(len(left), len(right))
    result = [Fraction(0) for _ in range(size)]
    for index, coefficient in enumerate(left):
        result[index] += coefficient
    for index, coefficient in enumerate(right):
        result[index] += coefficient
    return _trim(result)


def _second_derivative(coefficients: list[Fraction]) -> list[Fraction]:
    if len(coefficients) <= 2:
        return [Fraction(0)]
    return [
        Fraction((power + 1) * (power + 2)) * coefficients[power + 2]
        for power in range(len(coefficients) - 2)
    ]


def _sympy_rational(value: object) -> Fraction:
    rational = sp.Rational(value)
    return Fraction(int(rational.p), int(rational.q))


def _sturm_sequence(coefficients: list[int]) -> list[list[Fraction]]:
    first = sp.Poly(list(reversed(coefficients)), _X, domain=sp.QQ)
    sequence = [first, first.diff()]
    while True:
        remainder = sp.rem(sequence[-2], sequence[-1])
        if remainder.is_zero:
            break
        sequence.append(-remainder)
    result: list[list[Fraction]] = []
    for polynomial in sequence:
        descending = polynomial.all_coeffs()
        result.append([_sympy_rational(value) for value in reversed(descending)])
    return result


def _sign_variations(values: list[Fraction]) -> int:
    signs = [1 if value > 0 else -1 for value in values if value != 0]
    return sum(1 for left, right in zip(signs, signs[1:], strict=False) if left != right)


def _green_value(length: int, x_value: int, s_value: int) -> Fraction:
    lower = min(x_value, s_value)
    upper = max(x_value, s_value)
    return Fraction(lower * (length - upper), length)


def _negative_double_integral(f_coefficients: list[int]) -> list[Fraction]:
    result = [Fraction(0) for _ in range(len(f_coefficients) + 2)]
    for power, coefficient in enumerate(f_coefficients):
        result[power + 2] = -Fraction(coefficient, (power + 1) * (power + 2))
    return _trim(result)


def _bvp_particular(
    f_coefficients: list[int],
    length: int,
) -> list[Fraction]:
    double_integral = _negative_double_integral(f_coefficients)
    particular = list(double_integral)
    if len(particular) < 2:
        particular.extend([Fraction(0)] * (2 - len(particular)))
    particular[1] -= _evaluate(double_integral, length) / length
    return _trim(particular)


def _green_integral_coefficients(
    f_coefficients: list[int],
    length: int,
) -> list[Fraction]:
    """Independently integrate G(x,s)f(s) using the piecewise definition."""
    size = len(f_coefficients) + 3
    lower_integral = [Fraction(0) for _ in range(size)]
    upper_integral = [Fraction(0) for _ in range(size)]
    total = Fraction(0)
    for power, coefficient in enumerate(f_coefficients):
        lower_integral[power + 2] += Fraction(coefficient, power + 2)
        upper_integral[power + 1] += Fraction(coefficient * length, power + 1)
        upper_integral[power + 2] -= Fraction(coefficient, power + 2)
        total += Fraction(
            coefficient * length ** (power + 2),
            (power + 1) * (power + 2),
        )
    result = [Fraction(0) for _ in range(size + 1)]
    for index, coefficient in enumerate(lower_integral):
        result[index] += coefficient
        result[index + 1] -= coefficient / length
    result[1] += total / length
    for index, coefficient in enumerate(upper_integral):
        result[index + 1] -= coefficient / length
    return _trim(result)


def _shift_terms(
    coefficients: list[Fraction],
    wave_speed: int,
    time_sign: int,
) -> dict[tuple[int, int], Fraction]:
    result: dict[tuple[int, int], Fraction] = {}
    for degree, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        for t_power in range(degree + 1):
            x_power = degree - t_power
            factor = math.comb(degree, t_power) * (time_sign * wave_speed) ** t_power
            key = (x_power, t_power)
            result[key] = result.get(key, Fraction(0)) + coefficient * factor
    return {key: value for key, value in result.items() if value != 0}


def _scale_terms(
    terms: dict[tuple[int, int], Fraction],
    factor: Fraction,
) -> dict[tuple[int, int], Fraction]:
    return {key: value * factor for key, value in terms.items() if value * factor != 0}


def _add_terms(
    *term_maps: dict[tuple[int, int], Fraction],
) -> dict[tuple[int, int], Fraction]:
    result: dict[tuple[int, int], Fraction] = {}
    for term_map in term_maps:
        for key, value in term_map.items():
            result[key] = result.get(key, Fraction(0)) + value
    return {key: value for key, value in result.items() if value != 0}


def _differentiate_terms(
    terms: dict[tuple[int, int], Fraction],
    variable: int,
) -> dict[tuple[int, int], Fraction]:
    result: dict[tuple[int, int], Fraction] = {}
    for (x_power, t_power), coefficient in terms.items():
        powers = [x_power, t_power]
        if powers[variable] == 0:
            continue
        factor = powers[variable]
        powers[variable] -= 1
        key = (powers[0], powers[1])
        result[key] = result.get(key, Fraction(0)) + coefficient * factor
    return {key: value for key, value in result.items() if value != 0}


def _polynomial_terms(terms: dict[tuple[int, int], Fraction]) -> list[list[object]]:
    return [
        [fraction_text(terms[key]), [key[0], key[1]]] for key in sorted(terms) if terms[key] != 0
    ]


def _evaluate_terms(
    terms: dict[tuple[int, int], Fraction],
    x_value: int,
    t_value: int,
) -> Fraction:
    return sum(
        (
            coefficient * x_value**x_power * t_value**t_power
            for (x_power, t_power), coefficient in terms.items()
        ),
        Fraction(0),
    )


def _univariate_terms(coefficients: list[int]) -> list[list[object]]:
    return [
        [fraction_text(Fraction(coefficient)), [power, 0]]
        for power, coefficient in enumerate(coefficients)
        if coefficient != 0
    ]


def _terms_at_zero_time(
    terms: dict[tuple[int, int], Fraction],
) -> dict[tuple[int, int], Fraction]:
    return {
        (x_power, 0): coefficient
        for (x_power, t_power), coefficient in terms.items()
        if t_power == 0 and coefficient != 0
    }


@register_verifier
class SturmRootCountVerifier(L3SpecVerifierBase):
    verifier_id = "msc26_sturm_root_count_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        spec = _require_mapping(spec, label="problem_spec")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "sturm_root_count":
            raise CandidateParseError("unexpected task_type for Sturm verifier")
        inputs = _require_mapping(spec.get("inputs"), label="problem_spec inputs")
        coefficients = _require_integer_coefficients(
            inputs.get("coefficients"),
            label="coefficients",
            min_length=3,
            max_length=MAX_STURM_DEGREE + 1,
            max_abs_coefficient=MAX_STURM_COEFFICIENT,
            nonzero_leading=True,
        )
        a_value = _require_int(
            inputs.get("a"),
            label="a",
            minimum=-MAX_STURM_ENDPOINT,
            maximum=MAX_STURM_ENDPOINT,
        )
        b_value = _require_int(
            inputs.get("b"),
            label="b",
            minimum=-MAX_STURM_ENDPOINT,
            maximum=MAX_STURM_ENDPOINT,
        )
        if b_value <= a_value:
            raise CandidateParseError("Sturm interval must satisfy a < b")
        polynomial = sp.Poly(list(reversed(coefficients)), _X, domain=sp.ZZ)
        common = sp.gcd(polynomial, polynomial.diff())
        if sp.Poly(common, _X).degree() != 0:
            raise CandidateParseError("Sturm polynomial must be squarefree")
        integer_fractions = [Fraction(value) for value in coefficients]
        if _evaluate(integer_fractions, a_value) == 0:
            raise CandidateParseError("P(a) must be nonzero")
        if _evaluate(integer_fractions, b_value) == 0:
            raise CandidateParseError("P(b) must be nonzero")
        sturm = _sturm_sequence(coefficients)
        variations_a = _sign_variations([_evaluate(polynomial, a_value) for polynomial in sturm])
        variations_b = _sign_variations([_evaluate(polynomial, b_value) for polynomial in sturm])
        root_count = variations_a - variations_b
        if not 0 <= root_count <= len(coefficients) - 1:
            raise CandidateParseError("computed root count is out of bounds")
        endpoint_values = [
            _evaluate(integer_fractions, a_value),
            _evaluate(integer_fractions, b_value),
        ]
        sturm_text = [
            [fraction_text(coefficient) for coefficient in polynomial] for polynomial in sturm
        ]
        endpoint_text = [fraction_text(value) for value in endpoint_values]
        answer = {
            "sturm_coefficients": sturm_text,
            "sign_variations_a": variations_a,
            "sign_variations_b": variations_b,
            "root_count": root_count,
            "endpoint_values": endpoint_text,
        }
        steps = (
            step_text("sturm_sequence", sturm_coefficients=sturm_text),
            step_text(
                "sign_variations",
                sign_variations_a=variations_a,
                sign_variations_b=variations_b,
            ),
            step_text("root_count", root_count=root_count),
        )
        return answer, steps


@register_verifier
class BvpGreenVerifier(L3SpecVerifierBase):
    verifier_id = "msc34_bvp_green_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        spec = _require_mapping(spec, label="problem_spec")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "bvp_green":
            raise CandidateParseError("unexpected task_type for BVP verifier")
        inputs = _require_mapping(spec.get("inputs"), label="problem_spec inputs")
        f_coefficients = _require_integer_coefficients(
            inputs.get("f"),
            label="f",
            min_length=1,
            max_length=MAX_BVP_DEGREE + 1,
            max_abs_coefficient=MAX_BVP_COEFFICIENT,
            nonzero_leading=False,
        )
        length = _require_int(
            inputs.get("L"),
            label="L",
            minimum=1,
            maximum=MAX_BVP_COORDINATE,
        )
        boundary_a = _require_int(
            inputs.get("A"),
            label="A",
            minimum=-MAX_BVP_COORDINATE,
            maximum=MAX_BVP_COORDINATE,
        )
        boundary_b = _require_int(
            inputs.get("B"),
            label="B",
            minimum=-MAX_BVP_COORDINATE,
            maximum=MAX_BVP_COORDINATE,
        )
        raw_x_points = inputs.get("x_points")
        if not isinstance(raw_x_points, list) or not 1 <= len(raw_x_points) <= MAX_BVP_POINT_COUNT:
            raise CandidateParseError("x_points must be a bounded point list")
        x_points = [
            _require_int(
                point,
                label="x point",
                minimum=0,
                maximum=length,
            )
            for point in raw_x_points
        ]
        raw_green_points = inputs.get("green_points")
        if (
            not isinstance(raw_green_points, list)
            or not 1 <= len(raw_green_points) <= MAX_BVP_POINT_COUNT
        ):
            raise CandidateParseError("green_points must be a bounded pair list")
        green_points: list[tuple[int, int]] = []
        for raw_pair in raw_green_points:
            if not isinstance(raw_pair, list) or len(raw_pair) != 2:
                raise CandidateParseError("each green point must be an (x,s) pair")
            green_points.append(
                (
                    _require_int(
                        raw_pair[0],
                        label="green x",
                        minimum=0,
                        maximum=length,
                    ),
                    _require_int(
                        raw_pair[1],
                        label="green s",
                        minimum=0,
                        maximum=length,
                    ),
                )
            )
        particular = _bvp_particular(f_coefficients, length)
        correction = [Fraction(boundary_a), Fraction(boundary_b - boundary_a, length)]
        y_coefficients = _add_polynomials(particular, correction)
        f_fractions = [Fraction(value) for value in f_coefficients]
        if _trim([-value for value in _second_derivative(y_coefficients)]) != _trim(f_fractions):
            raise CandidateParseError("constructed y does not satisfy -y''=f")
        if _evaluate(y_coefficients, 0) != boundary_a:
            raise CandidateParseError("constructed y violates y(0)=A")
        if _evaluate(y_coefficients, length) != boundary_b:
            raise CandidateParseError("constructed y violates y(L)=B")
        green_integral = _green_integral_coefficients(f_coefficients, length)
        if green_integral != particular:
            raise CandidateParseError("Green integral does not match the particular")
        y_values = [_evaluate(y_coefficients, point) for point in x_points]
        green_values = [_green_value(length, x_value, s_value) for x_value, s_value in green_points]
        particular_text = [fraction_text(value) for value in particular]
        correction_text = [fraction_text(value) for value in correction]
        y_text = [fraction_text(value) for value in y_coefficients]
        y_values_text = [fraction_text(value) for value in y_values]
        green_values_text = [fraction_text(value) for value in green_values]
        answer = {
            "y_coefficients": y_text,
            "y_values": y_values_text,
            "green_values": green_values_text,
            "green_integral_coefficients": particular_text,
        }
        steps = (
            step_text(
                "particular_solution",
                particular_coefficients=particular_text,
            ),
            step_text(
                "boundary_correction",
                correction_coefficients=correction_text,
                y_coefficients=y_text,
            ),
            step_text(
                "green_evaluations",
                green_values=green_values_text,
                green_integral_coefficients=particular_text,
            ),
        )
        return answer, steps


@register_verifier
class WaveDalembertVerifier(L3SpecVerifierBase):
    verifier_id = "msc35_wave_dalembert_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        spec = _require_mapping(spec, label="problem_spec")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "wave_dalembert":
            raise CandidateParseError("unexpected task_type for wave verifier")
        inputs = _require_mapping(spec.get("inputs"), label="problem_spec inputs")
        f_coefficients = _require_integer_coefficients(
            inputs.get("f"),
            label="f",
            min_length=1,
            max_length=MAX_WAVE_DEGREE + 1,
            max_abs_coefficient=MAX_WAVE_COEFFICIENT,
            nonzero_leading=False,
        )
        g_coefficients = _require_integer_coefficients(
            inputs.get("g"),
            label="g",
            min_length=1,
            max_length=MAX_WAVE_DEGREE + 1,
            max_abs_coefficient=MAX_WAVE_COEFFICIENT,
            nonzero_leading=False,
        )
        wave_speed = _require_int(
            inputs.get("c"),
            label="c",
            minimum=1,
            maximum=MAX_WAVE_SPEED,
        )
        x_point = _require_int(
            inputs.get("x0"),
            label="x0",
            minimum=-MAX_WAVE_POINT,
            maximum=MAX_WAVE_POINT,
        )
        t_point = _require_int(
            inputs.get("t0"),
            label="t0",
            minimum=-MAX_WAVE_POINT,
            maximum=MAX_WAVE_POINT,
        )
        f_fractions = [Fraction(value) for value in f_coefficients]
        g_fractions = [Fraction(value) for value in g_coefficients]
        displacement = _scale_terms(
            _add_terms(
                _shift_terms(f_fractions, wave_speed, -1),
                _shift_terms(f_fractions, wave_speed, 1),
            ),
            Fraction(1, 2),
        )
        antiderivative = [Fraction(0)] + [
            Fraction(coefficient, power + 1) for power, coefficient in enumerate(g_fractions)
        ]
        velocity_integral = _scale_terms(
            _add_terms(
                _shift_terms(antiderivative, wave_speed, 1),
                _scale_terms(
                    _shift_terms(antiderivative, wave_speed, -1),
                    Fraction(-1),
                ),
            ),
            Fraction(1, 2 * wave_speed),
        )
        solution = _add_terms(displacement, velocity_integral)
        time_derivative = _differentiate_terms(solution, 1)
        residual = _add_terms(
            _differentiate_terms(time_derivative, 1),
            _scale_terms(
                _differentiate_terms(_differentiate_terms(solution, 0), 0),
                Fraction(-wave_speed * wave_speed),
            ),
        )
        if residual:
            raise CandidateParseError("d'Alembert solution has nonzero PDE residual")
        expected_displacement = {
            (power, 0): coefficient
            for power, coefficient in enumerate(f_fractions)
            if coefficient != 0
        }
        expected_velocity = {
            (power, 0): coefficient
            for power, coefficient in enumerate(g_fractions)
            if coefficient != 0
        }
        if _terms_at_zero_time(solution) != expected_displacement:
            raise CandidateParseError("solution fails the displacement initial condition")
        if _terms_at_zero_time(time_derivative) != expected_velocity:
            raise CandidateParseError("solution fails the velocity initial condition")
        solution_terms = _polynomial_terms(solution)
        initial_displacement_terms = _univariate_terms(f_coefficients)
        initial_velocity_terms = _univariate_terms(g_coefficients)
        u_at = _evaluate_terms(solution, x_point, t_point)
        u_t_at = _evaluate_terms(time_derivative, x_point, t_point)
        residual_terms = _polynomial_terms(residual)
        answer = {
            "solution_terms": solution_terms,
            "u_at": fraction_text(u_at),
            "u_t_at": fraction_text(u_t_at),
            "pde_residual_terms": residual_terms,
            "initial_displacement_terms": initial_displacement_terms,
            "initial_velocity_terms": initial_velocity_terms,
        }
        steps = (
            step_text(
                "dalembert_displacement",
                terms=_polynomial_terms(displacement),
            ),
            step_text(
                "velocity_integral",
                terms=_polynomial_terms(velocity_integral),
            ),
            step_text("solution_terms", terms=solution_terms),
            step_text(
                "pde_and_initial_checks",
                pde_residual_terms=residual_terms,
                initial_displacement_terms=initial_displacement_terms,
                initial_velocity_terms=initial_velocity_terms,
                u_at=fraction_text(u_at),
                u_t_at=fraction_text(u_t_at),
            ),
        )
        return answer, steps
