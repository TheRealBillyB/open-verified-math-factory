from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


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


def _sl2(rng: random.Random, bound: int, factors: int) -> list[list[int]]:
    matrix = [[1, 0], [0, 1]]
    for index in range(factors):
        parameter = rng.randint(-bound, bound)
        factor = [[1, parameter], [0, 1]] if index % 2 == 0 else [[1, 0], [parameter, 1]]
        matrix = _matmul(matrix, factor)
    return matrix


def _traceless(rng: random.Random, bound: int) -> list[list[int]]:
    a = rng.randint(-bound, bound)
    b = rng.randint(-bound, bound)
    c = rng.randint(-bound, bound)
    return [[a, b], [c, -a]]


@register_generator
class LieGroupFormsBridgeGenerator(L3SpecGenerator):
    generator_id = "msc22_58_lie_group_forms_v1"
    verifier_id = "msc22_58_lie_group_forms_verifier_v1"
    msc_codes = ("22E60", "58A10")
    msc_primary = "22"
    branch_name = "lie_group_forms_bridge"
    framing_type = "symbolic"
    structure_family = "msc22_58_lie_group_forms_family"
    seed_scope = "msc22_58_lie_group_forms_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 2 + 2 * difficulty
        factors = 1 + difficulty // 3
        x = _sl2(rng, bound, factors)
        g = _sl2(rng, bound, factors)
        a_matrix = _traceless(rng, bound)
        u_algebra = _traceless(rng, bound)
        v_algebra = _traceless(rng, bound)
        u = _matmul(x, u_algebra)
        v = _matmul(x, v_algebra)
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
        spec = {
            "spec_version": 1,
            "task_type": "lie_group_forms",
            "inputs": {
                "x": x,
                "g": g,
                "A": a_matrix,
                "u": u,
                "v": v,
                "factor_count": factors,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "U",
                    "V",
                    "bracket",
                    "omega_u",
                    "omega_v",
                    "pullback_u",
                    "pullback_v",
                    "d_omega_uv",
                    "left_invariant",
                ],
            },
        }
        answer = json_answer(
            {
                "U": u_algebra,
                "V": v_algebra,
                "bracket": bracket,
                "omega_u": omega_u,
                "omega_v": omega_v,
                "pullback_u": pullback_u,
                "pullback_v": pullback_v,
                "d_omega_uv": d_omega,
                "left_invariant": pullback_u == omega_u and pullback_v == omega_v,
            }
        )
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
        structure_key = (
            f"lie_group_forms:x={tuple(tuple(row) for row in x)}"
            f":g={tuple(tuple(row) for row in g)}"
            f":A={tuple(tuple(row) for row in a_matrix)}"
            f":u={tuple(tuple(row) for row in u)}"
            f":v={tuple(tuple(row) for row in v)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "On SL_2(Q), let omega^A_x(v) = tr(A*x^-1*v) be the "
            "left-invariant 1-form associated with traceless A = "
            f"{values['A']}. Here x = {values['x']}, the left translation is "
            f"L_g with g = {values['g']}, and tangent vectors at x are "
            f"u = {values['u']}, v = {values['v']}. Compute U = x^-1*u and "
            "V = x^-1*v, the Lie bracket [U,V] = U*V-V*U, the evaluations "
            "omega^A_x(u) and omega^A_x(v), their pullbacks under L_g at x, "
            "and d(omega^A)_x(u,v) = -tr(A*[U,V]). Return a JSON object with "
            "keys U, V, bracket (2 by 2 integer/rational matrices), omega_u, "
            "omega_v, pullback_u, pullback_v, d_omega_uv (exact rationals), "
            "and left_invariant (boolean)."
        )


@register_generator
class LieGroupFormsBridgeWordProblemGenerator(LieGroupFormsBridgeGenerator):
    generator_id = "msc22_58_lie_group_forms_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A Lie-group/differential-forms calculation uses SL_2(Q) with "
            f"x = {values['x']}, left translation by g = {values['g']}, "
            f"traceless A = {values['A']}, and tangent vectors u = {values['u']}, "
            f"v = {values['v']} at x. For omega^A_x(w) = tr(A*x^-1*w), "
            "compute U = x^-1*u, V = x^-1*v, [U,V], the form evaluations at "
            "u and v, their pullbacks by L_g, and d(omega)(u,v) = "
            "-tr(A*[U,V]). Return JSON with keys U, V, bracket, omega_u, "
            "omega_v, pullback_u, pullback_v, d_omega_uv, and left_invariant."
        )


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
    terms: list[list[object]],
) -> tuple[list[list[object]], list[list[object]]]:
    real_total: dict[tuple[int, ...], int] = {}
    imaginary_total: dict[tuple[int, ...], int] = {}
    for (real, imaginary), (first, second) in terms:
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
        raise ValueError("expected a Gaussian rational")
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


@register_generator
class PluriharmonicPolynomialBridgeGenerator(L3SpecGenerator):
    generator_id = "msc31_32_pluriharmonic_polynomial_v1"
    verifier_id = "msc31_32_pluriharmonic_polynomial_verifier_v1"
    msc_codes = ("31A05", "32A10")
    msc_primary = "31"
    branch_name = "pluriharmonic_bridge"
    framing_type = "symbolic"
    structure_family = "msc31_32_pluriharmonic_polynomial_family"
    seed_scope = "msc31_32_pluriharmonic_polynomial_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 1 + difficulty // 2
        bound = 3 + 2 * difficulty
        holomorphic_terms = []
        for first in range(degree + 1):
            for second in range(degree + 1 - first):
                real = rng.randint(-bound, bound)
                imaginary = rng.randint(-bound, bound)
                holomorphic_terms.append([[real, imaginary], [first, second]])
        if not any(real or imaginary for (real, imaginary), _ in holomorphic_terms):
            holomorphic_terms[0][0] = [1, 0]
        real_terms, imaginary_terms = _real_imag_terms(holomorphic_terms)
        point = [rng.randint(-bound, bound) for _ in range(4)]
        levi_real = _levi_from_terms(real_terms, point)
        levi_imaginary = _levi_from_terms(imaginary_terms, point)
        if _laplacian_terms(real_terms) or _laplacian_terms(imaginary_terms):
            raise RuntimeError("holomorphic real/imaginary parts must be harmonic")
        pluriharmonic = all(
            entry == ["0", "0"]
            for matrix in (levi_real, levi_imaginary)
            for row in matrix
            for entry in row
        )
        pluriharmonic = all(
            entry == ["0", "0"]
            for matrix in (levi_real, levi_imaginary)
            for row in matrix
            for entry in row
        )
        spec = {
            "spec_version": 1,
            "task_type": "pluriharmonic_polynomial",
            "inputs": {"holomorphic_terms": holomorphic_terms, "point": point},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "real_terms",
                    "imaginary_terms",
                    "laplacian_real",
                    "laplacian_imaginary",
                    "levi_real",
                    "levi_imaginary",
                    "pluriharmonic",
                ],
            },
        }
        answer = json_answer(
            {
                "real_terms": real_terms,
                "imaginary_terms": imaginary_terms,
                "laplacian_real": 0,
                "laplacian_imaginary": 0,
                "levi_real": levi_real,
                "levi_imaginary": levi_imaginary,
                "pluriharmonic": pluriharmonic,
            }
        )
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
        structure_key = (
            "pluriharmonic:"
            f"terms={tuple((tuple(c), tuple(p)) for c, p in holomorphic_terms)}"
            f":point={tuple(point)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "In C^2 write z_1=x_1+i*y_1 and z_2=x_2+i*y_2. A holomorphic "
            "polynomial has terms "
            f"{values['holomorphic_terms']}, where each entry is "
            "[[real,imaginary],[z_1_power,z_2_power]] for a coefficient "
            "(real+i*imaginary). Compute the real and imaginary parts u and "
            "v as real monomial terms [coefficient,[x_1,y_1,x_2,y_2 powers]], "
            "both Laplacians, and both Levi matrices "
            "L_(j,k)=d^2/(dz_j dbar_z_k) at "
            f"[x_1,y_1,x_2,y_2] = {values['point']}. Return a JSON object "
            "with keys real_terms, imaginary_terms, laplacian_real, "
            "laplacian_imaginary, levi_real, levi_imaginary (2 by 2 matrices "
            "of [real,imaginary] exact rational pairs), and pluriharmonic "
            "(boolean)."
        )


@register_generator
class PluriharmonicPolynomialBridgeWordProblemGenerator(PluriharmonicPolynomialBridgeGenerator):
    generator_id = "msc31_32_pluriharmonic_polynomial_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A holomorphic polynomial in C^2 has coefficient terms "
            f"{values['holomorphic_terms']}, each "
            "[[real,imaginary],[z_1_power,z_2_power]]. With "
            "z_1=x_1+i*y_1 and z_2=x_2+i*y_2, find its real and imaginary "
            "parts as real monomial coefficient lists, verify both "
            "Laplacians, and evaluate both Levi matrices "
            "d^2/(dz_j dbar_z_k) at "
            f"[x_1,y_1,x_2,y_2] = {values['point']}. Return JSON with keys "
            "real_terms, imaginary_terms, laplacian_real, "
            "laplacian_imaginary, levi_real, levi_imaginary (row-major "
            "[real,imaginary] pairs), and pluriharmonic."
        )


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
    return _evaluate_series(numerator, point) / _evaluate_series(denominator, point)


@register_generator
class KeplerPadeNewtonBridgeGenerator(L3SpecGenerator):
    generator_id = "msc41_65_85_kepler_pade_newton_v1"
    verifier_id = "msc41_65_85_kepler_pade_newton_verifier_v1"
    msc_codes = ("41A21", "65H05", "85A04")
    msc_primary = "41"
    branch_name = "kepler_pade_newton_bridge"
    framing_type = "symbolic"
    structure_family = "msc41_65_85_kepler_pade_newton_family"
    seed_scope = "msc41_65_85_kepler_pade_newton_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        m_max = 2 + difficulty // 3
        n_max = 2 + difficulty // 4
        anomaly_bound = 10 + 5 * difficulty
        eccentricity_bound = 5 + 2 * difficulty
        while True:
            numerator_degree = rng.randint(1, m_max)
            denominator_degree = rng.randint(1, n_max)
            eccentricity = Fraction(
                rng.randint(1, eccentricity_bound),
                rng.randint(eccentricity_bound + 1, 2 * eccentricity_bound + 1),
            )
            mean_anomaly = Fraction(
                rng.randint(1, anomaly_bound),
                rng.randint(1, anomaly_bound),
            )
            try:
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
                    continue
                newton = initial - residual / derivative
                sin_newton = _evaluate_rational(sin_num, sin_den, newton)
                residual_after = newton - eccentricity * sin_newton - mean_anomaly
                break
            except Exception:
                continue
        spec = {
            "spec_version": 1,
            "task_type": "kepler_pade_newton",
            "inputs": {
                "eccentricity": fraction_text(eccentricity),
                "mean_anomaly": fraction_text(mean_anomaly),
                "numerator_degree": numerator_degree,
                "denominator_degree": denominator_degree,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "pade_sine_numerator",
                    "pade_sine_denominator",
                    "pade_cosine_numerator",
                    "pade_cosine_denominator",
                    "initial_residual",
                    "initial_derivative",
                    "newton_anomaly",
                    "pade_residual_after_step",
                ],
            },
        }
        answer = json_answer(
            {
                "pade_sine_numerator": [fraction_text(value) for value in sin_num],
                "pade_sine_denominator": [fraction_text(value) for value in sin_den],
                "pade_cosine_numerator": [fraction_text(value) for value in cos_num],
                "pade_cosine_denominator": [fraction_text(value) for value in cos_den],
                "initial_residual": fraction_text(residual),
                "initial_derivative": fraction_text(derivative),
                "newton_anomaly": fraction_text(newton),
                "pade_residual_after_step": fraction_text(residual_after),
            }
        )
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
        structure_key = (
            f"kepler_pade_newton:e={fraction_text(eccentricity)}"
            f":M={fraction_text(mean_anomaly)}"
            f":m={numerator_degree}:n={denominator_degree}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Kepler's equation is M = E - e*sin(E). In this exact "
            "dimensionless calculation, replace sin(E) and cos(E) by their "
            f"Pade [{values['numerator_degree']}/{values['denominator_degree']}] "
            "approximants S(E)=p_s(E)/q_s(E) and C(E)=p_c(E)/q_c(E), with "
            "q(0)=1 and series matching through degree m+n. Use "
            f"e = {values['eccentricity']}, M = {values['mean_anomaly']}, and "
            "initial anomaly E_0 = M. Form F(E) = E-e*S(E)-M and "
            "F'(E) = 1-e*C(E), then perform one Newton step "
            "E_1 = E_0-F(E_0)/F'(E_0). Return a JSON object with keys "
            "pade_sine_numerator, pade_sine_denominator, "
            "pade_cosine_numerator, pade_cosine_denominator (ascending exact "
            "rational coefficient lists), initial_residual F(E_0), "
            "initial_derivative F'(E_0), newton_anomaly E_1, and "
            "pade_residual_after_step F(E_1)."
        )


@register_generator
class KeplerPadeNewtonBridgeWordProblemGenerator(KeplerPadeNewtonBridgeGenerator):
    generator_id = "msc41_65_85_kepler_pade_newton_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A Keplerian anomaly calculation uses the exact Pade "
            f"[{values['numerator_degree']}/{values['denominator_degree']}] "
            "model S(E) for sin(E) and C(E) for cos(E). For "
            f"e = {values['eccentricity']} and M = {values['mean_anomaly']}, "
            "solve one Newton step of F(E)=E-e*S(E)-M starting at E_0=M, "
            "using F'(E)=1-e*C(E). Return JSON with keys "
            "pade_sine_numerator, pade_sine_denominator, "
            "pade_cosine_numerator, pade_cosine_denominator (ascending "
            "exact rationals), initial_residual, initial_derivative, "
            "newton_anomaly, and pade_residual_after_step F(E_1)."
        )
