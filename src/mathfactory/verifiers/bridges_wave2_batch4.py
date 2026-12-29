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


def _matmul(first: list[list[int]], second: list[list[int]]) -> list[list[int]]:
    size = len(first)
    return [
        [
            sum(first[row][inner] * second[inner][column] for inner in range(size))
            for column in range(size)
        ]
        for row in range(size)
    ]


def _inverse_sl2(matrix: list[list[int]]) -> list[list[int]]:
    a, b = matrix[0]
    c, d = matrix[1]
    return [[d, -b], [-c, a]]


def _trace_product(first: list[list[int]], second: list[list[int]]) -> int:
    return sum(
        first[row][column] * second[column][row]
        for row in range(len(first))
        for column in range(len(first))
    )


def _matrix(value: object, *, label: str) -> list[list[int]]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in value)
        or any(
            isinstance(entry, bool) or not isinstance(entry, int) for row in value for entry in row
        )
    ):
        raise CandidateParseError(f"{label} must be a 2 by 2 integer matrix")
    return [[value[0][0], value[0][1]], [value[1][0], value[1][1]]]


@register_verifier
class LieGroupFormsBridgeVerifier(L3SpecVerifierBase):
    verifier_id = "msc22_58_lie_group_forms_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "lie_group_forms":
            raise CandidateParseError("unexpected task_type for Lie-form bridge")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        x = _matrix(inputs.get("x"), label="x")
        g = _matrix(inputs.get("g"), label="g")
        a_matrix = _matrix(inputs.get("A"), label="A")
        u = _matrix(inputs.get("u"), label="u")
        v = _matrix(inputs.get("v"), label="v")
        if x[0][0] * x[1][1] - x[0][1] * x[1][0] != 1 or g[0][0] * g[1][1] - g[0][1] * g[1][0] != 1:
            raise CandidateParseError("x and g must have determinant one")
        if a_matrix[0][0] + a_matrix[1][1] != 0:
            raise CandidateParseError("A must be traceless")
        x_inverse = _inverse_sl2(x)
        u_algebra = _matmul(x_inverse, u)
        v_algebra = _matmul(x_inverse, v)
        if u_algebra[0][0] + u_algebra[1][1] != 0 or v_algebra[0][0] + v_algebra[1][1] != 0:
            raise CandidateParseError("u and v must be tangent vectors")
        bracket = [
            [
                sum(
                    u_algebra[row][inner] * v_algebra[inner][column]
                    - v_algebra[row][inner] * u_algebra[inner][column]
                    for inner in range(2)
                )
                for column in range(2)
            ]
            for row in range(2)
        ]
        omega_u = _trace_product(a_matrix, u_algebra)
        omega_v = _trace_product(a_matrix, v_algebra)
        gx = _matmul(g, x)
        pullback_u = _trace_product(
            a_matrix,
            _matmul(_inverse_sl2(gx), _matmul(g, u)),
        )
        pullback_v = _trace_product(
            a_matrix,
            _matmul(_inverse_sl2(gx), _matmul(g, v)),
        )
        d_omega = -_trace_product(a_matrix, bracket)
        left_invariant = pullback_u == omega_u and pullback_v == omega_v
        answer = {
            "U": u_algebra,
            "V": v_algebra,
            "bracket": bracket,
            "omega_u": omega_u,
            "omega_v": omega_v,
            "pullback_u": pullback_u,
            "pullback_v": pullback_v,
            "d_omega_uv": d_omega,
            "left_invariant": left_invariant,
        }
        steps = (
            step_text(
                "maurer_cartan_vectors",
                value={"U": u_algebra, "V": v_algebra},
            ),
            step_text(
                "left_invariant_form_evaluations",
                value={
                    "omega_u": omega_u,
                    "omega_v": omega_v,
                    "pullback_u": pullback_u,
                    "pullback_v": pullback_v,
                },
            ),
            step_text("lie_bracket", value=bracket),
            step_text("exterior_derivative", value=d_omega),
        )
        return answer, steps


def _terms4(
    expression: sp.Expr,
    variables: tuple[sp.Symbol, ...],
) -> list[list[object]]:
    polynomial = sp.Poly(sp.expand(expression), *variables)
    result = []
    for powers, coefficient in sorted(polynomial.terms()):
        if coefficient:
            result.append([int(coefficient), list(powers)])
    return result


def _power_terms(power: int) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    real: dict[tuple[int, int], int] = {}
    imaginary: dict[tuple[int, int], int] = {}
    for index in range(power + 1):
        coefficient = math.comb(power, index)
        powers = (power - index, index)
        if index % 4 == 0:
            real[powers] = coefficient
        elif index % 4 == 1:
            imaginary[powers] = coefficient
        elif index % 4 == 2:
            real[powers] = -coefficient
        else:
            imaginary[powers] = -coefficient
    return real, imaginary


def _add_terms(*terms: dict[tuple[int, ...], int]) -> dict[tuple[int, ...], int]:
    result: dict[tuple[int, ...], int] = {}
    for term in terms:
        for powers, coefficient in term.items():
            result[powers] = result.get(powers, 0) + coefficient
    return {powers: coefficient for powers, coefficient in result.items() if coefficient}


def _scale_terms(
    terms: dict[tuple[int, ...], int],
    factor: int,
) -> dict[tuple[int, ...], int]:
    return {
        powers: coefficient * factor
        for powers, coefficient in terms.items()
        if coefficient * factor
    }


def _multiply_pair(
    first: dict[tuple[int, int], int],
    second: dict[tuple[int, int], int],
) -> dict[tuple[int, int, int, int], int]:
    result: dict[tuple[int, int, int, int], int] = {}
    for (first_x, first_y), first_coefficient in first.items():
        for (second_x, second_y), second_coefficient in second.items():
            powers = (first_x, first_y, second_x, second_y)
            result[powers] = result.get(powers, 0) + first_coefficient * second_coefficient
    return {powers: coefficient for powers, coefficient in result.items() if coefficient}


def _real_imag_terms(
    terms: list[tuple[int, int, int, int]],
) -> tuple[list[list[object]], list[list[object]]]:
    real_total: dict[tuple[int, ...], int] = {}
    imaginary_total: dict[tuple[int, ...], int] = {}
    for real, imaginary, first, second in terms:
        first_real, first_imaginary = _power_terms(first)
        second_real, second_imaginary = _power_terms(second)
        monomial_real = _add_terms(
            _multiply_pair(first_real, second_real),
            _scale_terms(_multiply_pair(first_imaginary, second_imaginary), -1),
        )
        monomial_imaginary = _add_terms(
            _multiply_pair(first_real, second_imaginary),
            _multiply_pair(first_imaginary, second_real),
        )
        real_total = _add_terms(
            real_total,
            _scale_terms(monomial_real, real),
            _scale_terms(monomial_imaginary, -imaginary),
        )
        imaginary_total = _add_terms(
            imaginary_total,
            _scale_terms(monomial_imaginary, real),
            _scale_terms(monomial_real, imaginary),
        )
    real_terms = [
        [coefficient, list(powers)]
        for powers, coefficient in sorted(real_total.items())
        if coefficient
    ]
    imaginary_terms = [
        [coefficient, list(powers)]
        for powers, coefficient in sorted(imaginary_total.items())
        if coefficient
    ]
    return real_terms, imaginary_terms


def _complex_pair(value: sp.Expr) -> list[str]:
    real = sp.simplify(sp.re(value))
    imaginary = sp.simplify(sp.im(value))
    if not real.is_Rational or not imaginary.is_Rational:
        raise CandidateParseError("expected a Gaussian rational")
    return [
        fraction_text(Fraction(int(real.p), int(real.q))),
        fraction_text(Fraction(int(imaginary.p), int(imaginary.q))),
    ]


def _levi_real(
    expression: sp.Expr,
    variables: tuple[sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol],
    point: list[int],
) -> list[list[list[str]]]:
    x1, y1, x2, y2 = variables
    matrix = []
    for first in range(2):
        row = []
        for second in range(2):
            x_first = (x1, x2)[first]
            y_first = (y1, y2)[first]
            x_second = (x1, x2)[second]
            y_second = (y1, y2)[second]
            real_part = sp.diff(expression, x_first, x_second) + sp.diff(
                expression, y_first, y_second
            )
            imag_part = sp.diff(expression, x_first, y_second) - sp.diff(
                expression, y_first, x_second
            )
            mixed = (real_part + sp.I * imag_part) / 4
            value = sp.expand(mixed.subs({x1: point[0], y1: point[1], x2: point[2], y2: point[3]}))
            row.append(_complex_pair(value))
        matrix.append(row)
    return matrix


def _parse_holomorphic_terms(value: object) -> list[tuple[int, int, int, int]]:
    if not isinstance(value, list) or not 1 <= len(value) <= 100:
        raise CandidateParseError("holomorphic terms must be a bounded list")
    terms = []
    for term in value:
        if (
            not isinstance(term, list)
            or len(term) != 2
            or not isinstance(term[0], list)
            or len(term[0]) != 2
            or any(isinstance(entry, bool) or not isinstance(entry, int) for entry in term[0])
            or not isinstance(term[1], list)
            or len(term[1]) != 2
            or any(
                isinstance(power, bool) or not isinstance(power, int) or power < 0
                for power in term[1]
            )
        ):
            raise CandidateParseError("invalid holomorphic term")
        terms.append((term[0][0], term[0][1], term[1][0], term[1][1]))
    return terms


def _combine_real_terms(terms: list[list[object]]) -> list[list[object]]:
    combined: dict[tuple[int, ...], int] = {}
    for coefficient, powers in terms:
        key = tuple(powers)
        combined[key] = combined.get(key, 0) + int(coefficient)
    return [
        [coefficient, list(powers)]
        for powers, coefficient in sorted(combined.items())
        if coefficient
    ]


def _second_derivative_terms(
    terms: list[list[object]],
    variable: int,
) -> list[list[object]]:
    result = []
    for coefficient, powers in terms:
        if powers[variable] < 2:
            continue
        new_powers = list(powers)
        multiplier = powers[variable] * (powers[variable] - 1)
        new_powers[variable] -= 2
        result.append([coefficient * multiplier, new_powers])
    return _combine_real_terms(result)


def _laplacian_terms(terms: list[list[object]]) -> list[list[object]]:
    result = []
    for variable in range(4):
        result.extend(_second_derivative_terms(terms, variable))
    return _combine_real_terms(result)


def _second_derivative_value(
    terms: list[list[object]],
    first: int,
    second: int,
    point: list[int],
) -> int:
    total = 0
    for coefficient, powers in terms:
        if first == second:
            if powers[first] < 2:
                continue
            multiplier = powers[first] * (powers[first] - 1)
            new_powers = list(powers)
            new_powers[first] -= 2
        else:
            if powers[first] < 1 or powers[second] < 1:
                continue
            multiplier = powers[first] * powers[second]
            new_powers = list(powers)
            new_powers[first] -= 1
            new_powers[second] -= 1
        value = coefficient * multiplier
        for power, coordinate in zip(new_powers, point, strict=True):
            value *= coordinate**power
        total += value
    return total


def _levi_from_terms(
    terms: list[list[object]],
    point: list[int],
) -> list[list[list[str]]]:
    matrix = []
    variable_pairs = ((0, 1), (2, 3))
    for _first, (x_first, y_first) in enumerate(variable_pairs):
        row = []
        for _second, (x_second, y_second) in enumerate(variable_pairs):
            real_part = _second_derivative_value(
                terms,
                x_first,
                x_second,
                point,
            ) + _second_derivative_value(terms, y_first, y_second, point)
            imaginary_part = _second_derivative_value(
                terms,
                x_first,
                y_second,
                point,
            ) - _second_derivative_value(terms, y_first, x_second, point)
            row.append(
                [
                    fraction_text(Fraction(real_part, 4)),
                    fraction_text(Fraction(imaginary_part, 4)),
                ]
            )
        matrix.append(row)
    return matrix


@register_verifier
class PluriharmonicPolynomialBridgeVerifier(L3SpecVerifierBase):
    verifier_id = "msc31_32_pluriharmonic_polynomial_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "pluriharmonic_polynomial":
            raise CandidateParseError("unexpected task_type for pluriharmonic bridge")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        terms = _parse_holomorphic_terms(inputs.get("holomorphic_terms"))
        point = inputs.get("point")
        if (
            not isinstance(point, list)
            or len(point) != 4
            or any(isinstance(value, bool) or not isinstance(value, int) for value in point)
        ):
            raise CandidateParseError("point must contain four integers")
        real_terms, imaginary_terms = _real_imag_terms(terms)
        levi_real = _levi_from_terms(real_terms, point)
        levi_imaginary = _levi_from_terms(imaginary_terms, point)
        laplacian_real = _laplacian_terms(real_terms)
        laplacian_imaginary = _laplacian_terms(imaginary_terms)
        if laplacian_real or laplacian_imaginary:
            raise CandidateParseError("real and imaginary parts must be harmonic")
        pluriharmonic = all(
            entry == ["0", "0"]
            for matrix in (levi_real, levi_imaginary)
            for row in matrix
            for entry in row
        )
        answer = {
            "real_terms": real_terms,
            "imaginary_terms": imaginary_terms,
            "laplacian_real": 0,
            "laplacian_imaginary": 0,
            "levi_real": levi_real,
            "levi_imaginary": levi_imaginary,
            "pluriharmonic": pluriharmonic,
        }
        steps = (
            step_text("real_part", value=real_terms),
            step_text("imaginary_part", value=imaginary_terms),
            step_text(
                "laplacians",
                value={"real": 0, "imaginary": 0},
            ),
            step_text(
                "levi_forms",
                value={"real": levi_real, "imaginary": levi_imaginary},
            ),
        )
        return answer, steps


def _pade_taylor(function: str, order: int) -> list[Fraction]:
    values = []
    for power in range(order + 1):
        if function == "sin":
            value = Fraction(
                (0, 1, 0, -1)[power % 4],
                math.factorial(power),
            )
        else:
            value = Fraction(
                (1, 0, -1, 0)[power % 4],
                math.factorial(power),
            )
        values.append(value)
    return values


def _pade_solve(
    taylor: list[Fraction],
    numerator_degree: int,
    denominator_degree: int,
) -> tuple[list[Fraction], list[Fraction]]:
    matrix = []
    rhs = []
    for row in range(denominator_degree):
        power = numerator_degree + 1 + row
        matrix.append(
            [
                taylor[power - column] if power >= column else 0
                for column in range(1, denominator_degree + 1)
            ]
        )
        rhs.append(-taylor[power])
    try:
        matrix_sp = sp.Matrix(
            [[sp.Rational(value.numerator, value.denominator) for value in row] for row in matrix]
        )
        rhs_sp = sp.Matrix([sp.Rational(value.numerator, value.denominator) for value in rhs])
        symbols = sp.symbols(f"q0:{denominator_degree}")
        solution_set = sp.linsolve((matrix_sp, rhs_sp), symbols)
        if solution_set is sp.EmptySet:
            raise ValueError("singular Pade system")
        solution = list(solution_set)[0]
        free_symbols = set().union(*(value.free_symbols for value in solution))
        solution = [
            sp.simplify(value.subs({symbol: 0 for symbol in free_symbols})) for value in solution
        ]
    except Exception as exc:
        raise CandidateParseError("Pade system is singular") from exc
    denominator = [Fraction(1)] + [Fraction(int(value.p), int(value.q)) for value in solution]
    numerator = []
    for power in range(numerator_degree + 1):
        numerator.append(
            sum(
                (
                    denominator[column] * taylor[power - column]
                    for column in range(min(denominator_degree, power) + 1)
                ),
                Fraction(0),
            )
        )
    for power in range(numerator_degree + denominator_degree + 1):
        p_value = numerator[power] if power <= numerator_degree else Fraction(0)
        q_value = sum(
            (
                denominator[column] * taylor[power - column]
                for column in range(min(denominator_degree, power) + 1)
            ),
            Fraction(0),
        )
        if p_value != q_value:
            raise CandidateParseError("Pade series matching failed")
    return numerator, denominator


def _evaluate_series(coefficients: list[Fraction], point: Fraction) -> Fraction:
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = result * point + coefficient
    return result


def _evaluate_rational(
    numerator: list[Fraction],
    denominator: list[Fraction],
    point: Fraction,
) -> Fraction:
    denominator_value = _evaluate_series(denominator, point)
    if denominator_value == 0:
        raise CandidateParseError("Pade denominator vanishes at evaluation point")
    return _evaluate_series(numerator, point) / denominator_value


@register_verifier
class KeplerPadeNewtonBridgeVerifier(L3SpecVerifierBase):
    verifier_id = "msc41_65_85_kepler_pade_newton_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "kepler_pade_newton":
            raise CandidateParseError("unexpected task_type for Kepler bridge")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        eccentricity = fraction_value(
            inputs.get("eccentricity"),
            label="eccentricity",
        )
        mean_anomaly = fraction_value(
            inputs.get("mean_anomaly"),
            label="mean_anomaly",
        )
        numerator_degree = inputs.get("numerator_degree")
        denominator_degree = inputs.get("denominator_degree")
        if (
            not 0 < eccentricity < 1
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in (numerator_degree, denominator_degree)
            )
            or numerator_degree > 8
            or denominator_degree > 8
        ):
            raise CandidateParseError("invalid Kepler Pade inputs")
        sin_taylor = _pade_taylor(
            "sin",
            numerator_degree + denominator_degree,
        )
        cos_taylor = _pade_taylor(
            "cos",
            numerator_degree + denominator_degree,
        )
        sin_num, sin_den = _pade_solve(
            sin_taylor,
            numerator_degree,
            denominator_degree,
        )
        cos_num, cos_den = _pade_solve(
            cos_taylor,
            numerator_degree,
            denominator_degree,
        )
        initial = mean_anomaly
        sin_initial = _evaluate_rational(sin_num, sin_den, initial)
        cos_initial = _evaluate_rational(cos_num, cos_den, initial)
        residual = initial - eccentricity * sin_initial - mean_anomaly
        derivative = 1 - eccentricity * cos_initial
        if derivative == 0:
            raise CandidateParseError("Newton derivative is zero")
        newton = initial - residual / derivative
        sin_newton = _evaluate_rational(sin_num, sin_den, newton)
        residual_after = newton - eccentricity * sin_newton - mean_anomaly
        answer = {
            "pade_sine_numerator": [fraction_text(value) for value in sin_num],
            "pade_sine_denominator": [fraction_text(value) for value in sin_den],
            "pade_cosine_numerator": [fraction_text(value) for value in cos_num],
            "pade_cosine_denominator": [fraction_text(value) for value in cos_den],
            "initial_residual": fraction_text(residual),
            "initial_derivative": fraction_text(derivative),
            "newton_anomaly": fraction_text(newton),
            "pade_residual_after_step": fraction_text(residual_after),
        }
        steps = (
            step_text(
                "pade_sine",
                numerator=[fraction_text(value) for value in sin_num],
                denominator=[fraction_text(value) for value in sin_den],
            ),
            step_text(
                "pade_cosine",
                numerator=[fraction_text(value) for value in cos_num],
                denominator=[fraction_text(value) for value in cos_den],
            ),
            step_text(
                "newton_step",
                residual=fraction_text(residual),
                derivative=fraction_text(derivative),
                anomaly=fraction_text(newton),
            ),
            step_text(
                "pade_residual_after_step",
                value=fraction_text(residual_after),
            ),
        )
        return answer, steps
