from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_X = sp.Symbol("x")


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


def _random_integer_polynomial(
    rng: random.Random,
    degree: int,
    bound: int,
) -> list[int]:
    coefficients = [rng.randint(-bound, bound) for _ in range(degree)]
    leading = 0
    while leading == 0:
        leading = rng.randint(-bound, bound)
    coefficients.append(leading)
    return coefficients


def _sympy_rational(value: object) -> Fraction:
    rational = sp.Rational(value)
    return Fraction(int(rational.p), int(rational.q))


def _sturm_sequence(coefficients: list[int]) -> list[list[Fraction]]:
    """Exact Euclidean Sturm sequence, ordered from the constant term upward."""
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


def _is_squarefree(coefficients: list[int]) -> bool:
    polynomial = sp.Poly(list(reversed(coefficients)), _X, domain=sp.ZZ)
    common = sp.gcd(polynomial, polynomial.diff())
    return sp.Poly(common, _X).degree() == 0


def _negative_double_integral(f_coefficients: list[int]) -> list[Fraction]:
    """Return q with q(0)=q'(0)=0 and q''=-f using exact integration."""
    result = [Fraction(0) for _ in range(len(f_coefficients) + 2)]
    for power, coefficient in enumerate(f_coefficients):
        result[power + 2] = -Fraction(coefficient, (power + 1) * (power + 2))
    return _trim(result)


def _bvp_particular(
    f_coefficients: list[int],
    length: int,
) -> list[Fraction]:
    """Zero-Dirichlet particular solution obtained by two exact integrations."""
    double_integral = _negative_double_integral(f_coefficients)
    particular = list(double_integral)
    if len(particular) < 2:
        particular.extend([Fraction(0)] * (2 - len(particular)))
    particular[1] -= _evaluate(double_integral, length) / length
    return _trim(particular)


def _green_value(length: int, x_value: int, s_value: int) -> Fraction:
    lower = min(x_value, s_value)
    upper = max(x_value, s_value)
    return Fraction(lower * (length - upper), length)


def _shift_terms(
    coefficients: list[Fraction],
    wave_speed: int,
    time_sign: int,
) -> dict[tuple[int, int], Fraction]:
    """Expand coefficients(x + time_sign*c*t) exactly."""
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


@register_generator
class SturmRootCountGenerator(L3SpecGenerator):
    generator_id = "msc26_sturm_root_count_v1"
    verifier_id = "msc26_sturm_root_count_verifier_v1"
    msc_codes = ("26C10",)
    msc_primary = "26"
    branch_name = "real_algebraic_root_counting"
    framing_type = "symbolic"
    structure_family = "msc26_sturm_root_count_family"
    seed_scope = "msc26_sturm_root_count_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 2 + (difficulty - 1) * 5 // 9
        coefficient_bound = 6 + 2 * difficulty
        for _ in range(1000):
            coefficients = _random_integer_polynomial(rng, degree, coefficient_bound)
            if _is_squarefree(coefficients):
                break
        else:
            raise RuntimeError("failed to sample a squarefree integer polynomial")
        endpoint_bound = 5 + difficulty
        for _ in range(1000):
            first = rng.randint(-endpoint_bound, endpoint_bound)
            second = rng.randint(-endpoint_bound, endpoint_bound)
            if first == second:
                continue
            a_value, b_value = sorted((first, second))
            if (
                _evaluate([Fraction(value) for value in coefficients], a_value) != 0
                and _evaluate([Fraction(value) for value in coefficients], b_value) != 0
            ):
                break
        else:
            raise RuntimeError("failed to sample an interval with nonzero endpoints")
        sturm = _sturm_sequence(coefficients)
        values_a = [_evaluate(polynomial, a_value) for polynomial in sturm]
        values_b = [_evaluate(polynomial, b_value) for polynomial in sturm]
        variations_a = _sign_variations(values_a)
        variations_b = _sign_variations(values_b)
        root_count = variations_a - variations_b
        if root_count < 0:
            raise RuntimeError("Sturm count produced a negative root count")
        endpoint_values = [
            _evaluate([Fraction(value) for value in coefficients], a_value),
            _evaluate([Fraction(value) for value in coefficients], b_value),
        ]
        sturm_text = [
            [fraction_text(coefficient) for coefficient in polynomial] for polynomial in sturm
        ]
        endpoint_text = [fraction_text(value) for value in endpoint_values]
        spec = {
            "spec_version": 1,
            "task_type": "sturm_root_count",
            "inputs": {
                "coefficients": coefficients,
                "a": a_value,
                "b": b_value,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "sturm_coefficients",
                    "sign_variations_a",
                    "sign_variations_b",
                    "root_count",
                    "endpoint_values",
                ],
            },
        }
        answer = json_answer(
            {
                "sturm_coefficients": sturm_text,
                "sign_variations_a": variations_a,
                "sign_variations_b": variations_b,
                "root_count": root_count,
                "endpoint_values": endpoint_text,
            }
        )
        steps = (
            step_text("sturm_sequence", sturm_coefficients=sturm_text),
            step_text(
                "sign_variations",
                sign_variations_a=variations_a,
                sign_variations_b=variations_b,
            ),
            step_text("root_count", root_count=root_count),
        )
        structure_key = (
            f"sturm_root_count:coefficients={tuple(coefficients)}:a={a_value}:b={b_value}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Let P be the squarefree polynomial with ascending integer "
            f"coefficient list {values['coefficients']} (index k is the "
            "coefficient of x^k). Consider the open interval "
            f"({values['a']}, {values['b']}). Build the exact Sturm sequence "
            "P_0=P, P_1=P', P_(i+1)=-rem(P_(i-1),P_i) over the rationals, "
            "stopping before the zero polynomial. For either endpoint t, "
            "evaluate every Sturm polynomial at t, delete the zero values, "
            "and let V(t) be the number of sign changes between consecutive "
            "remaining values. Sturm's theorem gives the number of distinct "
            "real roots in the open interval (a,b) as V(a)-V(b). Return a "
            "JSON object with keys sturm_coefficients (a list of ascending "
            "coefficient lists, one per Sturm polynomial, with exact "
            "rational-string coefficients), sign_variations_a, "
            "sign_variations_b, root_count, and endpoint_values ([P(a),P(b)] "
            "as exact rational strings)."
        )


@register_generator
class SturmRootCountWordProblemGenerator(SturmRootCountGenerator):
    generator_id = "msc26_sturm_root_count_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A real-root isolation task uses the squarefree polynomial P "
            f"with ascending coefficients {values['coefficients']} and the "
            f"open interval ({values['a']}, {values['b']}). Use the exact "
            "rational Sturm chain P_0=P, P_1=P', "
            "P_(i+1)=-rem(P_(i-1),P_i), ending before the zero remainder. "
            "At each endpoint, discard zero entries from the list of chain "
            "values and count sign changes; the open-interval root count is "
            "the difference V(a)-V(b), where zeros are ignored in V. Return "
            "JSON with sturm_coefficients (each chain polynomial listed from "
            "constant term upward with exact rational-string coefficients), "
            "sign_variations_a, sign_variations_b, root_count, and "
            "endpoint_values [P(a),P(b)] as exact rational strings."
        )


@register_generator
class BvpGreenGenerator(L3SpecGenerator):
    generator_id = "msc34_bvp_green_v1"
    verifier_id = "msc34_bvp_green_verifier_v1"
    msc_codes = ("34B05",)
    msc_primary = "34"
    branch_name = "boundary_value_problems"
    framing_type = "symbolic"
    structure_family = "msc34_bvp_green_family"
    seed_scope = "msc34_bvp_green_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = min(8, 1 + difficulty)
        coefficient_bound = 4 + 2 * difficulty
        f_coefficients = _random_integer_polynomial(rng, degree, coefficient_bound)
        length = rng.randint(2, max(2, min(20, 4 + difficulty)))
        coordinate_bound = min(20, 2 + difficulty)
        boundary_a = rng.randint(-coordinate_bound, coordinate_bound)
        boundary_b = rng.randint(-coordinate_bound, coordinate_bound)
        interior = list(range(1, length))
        point_count = min(3, 1 + difficulty // 3, len(interior))
        x_points = sorted(rng.sample(interior, point_count))
        pair_count = min(3, 1 + difficulty // 4, len(interior) ** 2)
        interior_pairs = [(x_value, s_value) for x_value in interior for s_value in interior]
        green_pairs = sorted(rng.sample(interior_pairs, pair_count))
        green_points = [list(pair) for pair in green_pairs]

        particular = _bvp_particular(f_coefficients, length)
        correction = [Fraction(boundary_a), Fraction(boundary_b - boundary_a, length)]
        y_coefficients = _add_polynomials(particular, correction)
        y_values = [_evaluate(y_coefficients, point) for point in x_points]
        green_values = [_green_value(length, x_value, s_value) for x_value, s_value in green_pairs]
        particular_text = [fraction_text(value) for value in particular]
        correction_text = [fraction_text(value) for value in correction]
        y_text = [fraction_text(value) for value in y_coefficients]
        y_values_text = [fraction_text(value) for value in y_values]
        green_values_text = [fraction_text(value) for value in green_values]
        spec = {
            "spec_version": 1,
            "task_type": "bvp_green",
            "inputs": {
                "f": f_coefficients,
                "L": length,
                "A": boundary_a,
                "B": boundary_b,
                "x_points": x_points,
                "green_points": green_points,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "y_coefficients",
                    "y_values",
                    "green_values",
                    "green_integral_coefficients",
                ],
            },
        }
        answer = json_answer(
            {
                "y_coefficients": y_text,
                "y_values": y_values_text,
                "green_values": green_values_text,
                "green_integral_coefficients": particular_text,
            }
        )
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
        structure_key = (
            f"bvp_green:f={tuple(f_coefficients)}:L={length}"
            f":A={boundary_a}:B={boundary_b}:x={tuple(x_points)}"
            f":green={tuple(green_pairs)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Solve the boundary value problem -y''=f(x) on "
            f"[0,{values['L']}], with y(0)={values['A']} and "
            f"y({values['L']})={values['B']}, where f has ascending integer "
            f"coefficient list {values['f']}. Let G(x,s)=x_<(L-x_>)/L with "
            "x_<=min(x,s) and x_>=max(x,s); this is the zero-Dirichlet "
            "Green's function for -d^2/dx^2. Compute the particular solution "
            "by exact two-fold integration and then apply the linear boundary "
            "correction. Return a JSON object with keys y_coefficients "
            "(ascending exact rational strings), y_values (values at "
            f"x_points={values['x_points']} in the listed order), green_values "
            "(G(x,s) for the pairs "
            f"green_points={values['green_points']} in the listed order), and "
            "green_integral_coefficients (ascending coefficients of "
            "integral_0^L G(x,s)f(s)ds, which equals the zero-Dirichlet "
            "particular solution)."
        )


@register_generator
class BvpGreenWordProblemGenerator(BvpGreenGenerator):
    generator_id = "msc34_bvp_green_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A steady one-dimensional boundary-value model satisfies "
            f"-y''=f(x) on 0<=x<={values['L']}, with end values "
            f"y(0)={values['A']} and y({values['L']})={values['B']}. The "
            f"source polynomial f has ascending integer coefficients "
            f"{values['f']}. Use the zero-Dirichlet Green function "
            "G(x,s)=x_<(L-x_>)/L, where x_<=min(x,s) and x_>=max(x,s), and "
            "exact rational integration. Return JSON with y_coefficients "
            "(constant term first), y_values at "
            f"{values['x_points']} in order, green_values for the (x,s) pairs "
            f"{values['green_points']} in order, and "
            "green_integral_coefficients for integral_0^L G(x,s)f(s)ds (the "
            "zero-Dirichlet particular solution)."
        )


@register_generator
class WaveDalembertGenerator(L3SpecGenerator):
    generator_id = "msc35_wave_dalembert_v1"
    verifier_id = "msc35_wave_dalembert_verifier_v1"
    msc_codes = ("35L15",)
    msc_primary = "35"
    branch_name = "partial_differential_equations"
    framing_type = "symbolic"
    structure_family = "msc35_wave_dalembert_family"
    seed_scope = "msc35_wave_dalembert_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        max_degree = min(10, 1 + difficulty)
        coefficient_bound = min(100, 10 * difficulty)
        displacement_degree = max_degree
        velocity_degree = rng.randint(max(1, max_degree - 2), max_degree)
        f_coefficients = _random_integer_polynomial(
            rng,
            displacement_degree,
            coefficient_bound,
        )
        g_coefficients = _random_integer_polynomial(
            rng,
            velocity_degree,
            coefficient_bound,
        )
        wave_speed = rng.randint(1, min(20, 2 + difficulty))
        point_bound = min(50, 5 + 5 * difficulty)
        x_point = rng.randint(-point_bound, point_bound)
        t_point = rng.randint(0, point_bound)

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
            raise RuntimeError("exact d'Alembert solution has nonzero PDE residual")
        solution_terms = _polynomial_terms(solution)
        initial_displacement_terms = _univariate_terms(f_coefficients)
        initial_velocity_terms = _univariate_terms(g_coefficients)
        u_at = _evaluate_terms(solution, x_point, t_point)
        u_t_at = _evaluate_terms(time_derivative, x_point, t_point)
        residual_terms = _polynomial_terms(residual)
        spec = {
            "spec_version": 1,
            "task_type": "wave_dalembert",
            "inputs": {
                "f": f_coefficients,
                "g": g_coefficients,
                "c": wave_speed,
                "x0": x_point,
                "t0": t_point,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "solution_terms",
                    "u_at",
                    "u_t_at",
                    "pde_residual_terms",
                    "initial_displacement_terms",
                    "initial_velocity_terms",
                ],
            },
        }
        answer = json_answer(
            {
                "solution_terms": solution_terms,
                "u_at": fraction_text(u_at),
                "u_t_at": fraction_text(u_t_at),
                "pde_residual_terms": residual_terms,
                "initial_displacement_terms": initial_displacement_terms,
                "initial_velocity_terms": initial_velocity_terms,
            }
        )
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
        structure_key = (
            f"wave_dalembert:f={tuple(f_coefficients)}:g={tuple(g_coefficients)}"
            f":c={wave_speed}:x0={x_point}:t0={t_point}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Solve the whole-line wave equation u_tt=c^2*u_xx with "
            f"c={values['c']}, initial displacement u(x,0)=f(x), and initial "
            "velocity u_t(x,0)=g(x), where f and g have ascending integer "
            f"coefficient lists f={values['f']} and g={values['g']} (index k "
            "multiplies x^k). Use d'Alembert's formula "
            "u=1/2(f(x-ct)+f(x+ct))+1/(2c)*integral_(x-ct)^(x+ct)g(s)ds. "
            "Write a polynomial in x and t as a list of "
            "[coefficient,[x_power,t_power]] terms with exact "
            "rational-string coefficients, omitting zero terms and sorting "
            "lexicographically by (x_power,t_power). Return a JSON object "
            "with keys solution_terms for u(x,t), u_at and u_t_at evaluated "
            f"at (x0,t0)=({values['x0']},{values['t0']}), "
            "pde_residual_terms for u_tt-c^2*u_xx (empty when the PDE holds), "
            "initial_displacement_terms for u(x,0), and "
            "initial_velocity_terms for u_t(x,0)."
        )


@register_generator
class WaveDalembertWordProblemGenerator(WaveDalembertGenerator):
    generator_id = "msc35_wave_dalembert_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "An infinite string has wave speed "
            f"c={values['c']}. Its initial displacement and transverse "
            "velocity are polynomials with ascending integer coefficients "
            f"f={values['f']} and g={values['g']}. Find u(x,t) from "
            "u_tt=c^2*u_xx, u(x,0)=f(x), u_t(x,0)=g(x) using "
            "u=1/2(f(x-ct)+f(x+ct))+1/(2c)*integral_(x-ct)^(x+ct)g(s)ds. "
            "Represent every polynomial as [coefficient,[x_power,t_power]] "
            "terms with exact rational-string coefficients, no zero terms, "
            "sorted lexicographically by (x_power,t_power). Return JSON with "
            "solution_terms, u_at and u_t_at at "
            f"(x0,t0)=({values['x0']},{values['t0']}), "
            "pde_residual_terms (the zero polynomial is []), "
            "initial_displacement_terms, and initial_velocity_terms."
        )
