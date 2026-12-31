from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_LYAPUNOV_FIELDS = [
    "P",
    "symmetry",
    "positive_definite",
    "sylvester_minors",
    "lyapunov_residual",
]
_TRANSPORT_FIELDS = [
    "solution_terms",
    "residual_terms",
    "initial_terms",
    "evaluations",
]
_INTERVAL_FIELDS = [
    "orbit",
    "periodic_start",
    "period",
    "multiplier",
    "derivative_factors",
]

_LYAPUNOV_OUTPUT = (
    "Return a JSON object with exactly the keys P, symmetry, positive_definite, "
    "sylvester_minors, and lyapunov_residual. P is the symmetric 2 by 2 rational "
    "matrix, written as a list of rows of canonical rational strings, that solves "
    "A^T P + P A = -Q. symmetry and positive_definite are booleans. "
    "sylvester_minors is [p11, det(P)] in canonical rational strings, and "
    "lyapunov_residual is the 2 by 2 zero matrix in the same string encoding."
)

_TRANSPORT_OUTPUT = (
    "Return a JSON object with exactly the keys solution_terms, residual_terms, "
    "initial_terms, and evaluations. solution_terms is the canonical ascending "
    "list of [coefficient, [x_power, t_power]] pairs for u(x,t), with coefficients "
    "written as rational strings. residual_terms encodes u_t + c*u_x - f and "
    "initial_terms encodes u(x,0) - g(x), both in the same canonical form and both "
    "empty when the equation and initial condition hold. evaluations is the list "
    "of exact rational values of u(x,t) at the requested points in their stated order."
)

_INTERVAL_OUTPUT = (
    "Return a JSON object with exactly the keys orbit, periodic_start, period, "
    "multiplier, and derivative_factors. orbit is the list of exact rational "
    "strings x_0,...,x_m. Scan x_1,x_2,... in order and stop at the first value "
    "that has already appeared: periodic_start is the earlier index, period is "
    "the difference of the indices, and both are null if no repeat occurs by x_m. "
    "derivative_factors contains one exact rational derivative per transition, and "
    "multiplier is the product over the detected cycle, or null when no cycle is "
    "detected."
)


def _fraction_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _matrix_text(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _matmul(
    left: list[list[Fraction]],
    right: list[list[Fraction]],
) -> list[list[Fraction]]:
    return [
        [
            sum((left[row][k] * right[k][column] for k in range(2)), Fraction(0))
            for column in range(2)
        ]
        for row in range(2)
    ]


def _transpose(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[matrix[column][row] for column in range(2)] for row in range(2)]


def _random_stable_core(
    rng: random.Random,
    bound: int,
) -> list[list[Fraction]]:
    first_rate = rng.randint(1, bound)
    second_rate = rng.randint(1, bound)
    rotation = rng.randint(-bound, bound)
    return [
        [Fraction(-first_rate), Fraction(rotation)],
        [Fraction(-rotation), Fraction(-second_rate)],
    ]


def _unimodular_pair(
    rng: random.Random,
    bound: int,
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    upper = rng.randint(-bound, bound)
    lower = rng.randint(-bound, bound)
    if upper == 0 and lower == 0:
        upper = rng.choice((-1, 1))
    transform = [
        [Fraction(1 + upper * lower), Fraction(upper)],
        [Fraction(lower), Fraction(1)],
    ]
    inverse = [
        [Fraction(1), Fraction(-upper)],
        [Fraction(-lower), Fraction(1 + upper * lower)],
    ]
    return transform, inverse


def _lyapunov_solution(
    a_matrix: list[list[Fraction]],
    q_matrix: list[list[Fraction]],
) -> tuple[Fraction, Fraction, Fraction]:
    a_value, b_value = a_matrix[0]
    c_value, d_value = a_matrix[1]
    q00 = q_matrix[0][0]
    q01 = q_matrix[0][1]
    q11 = q_matrix[1][1]
    coefficients = [
        [2 * a_value, 2 * c_value, Fraction(0)],
        [b_value, a_value + d_value, c_value],
        [Fraction(0), 2 * b_value, 2 * d_value],
    ]
    rhs = [-q00, -q01, -q11]
    augmented = [row[:] + [value] for row, value in zip(coefficients, rhs, strict=True)]
    size = 3
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if augmented[row][column] != 0),
            None,
        )
        if pivot is None:
            raise RuntimeError("Hurwitz Lyapunov system unexpectedly singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [entry / pivot_value for entry in augmented[column]]
        for row in range(size):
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
    return augmented[0][3], augmented[1][3], augmented[2][3]


def _lyapunov_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    core_bound = 2 + difficulty
    denominator = 1 if difficulty <= 2 else rng.randint(1, 1 + difficulty // 3)
    for _ in range(64):
        core = _random_stable_core(rng, core_bound)
        transform, inverse = _unimodular_pair(rng, 1 + difficulty // 4)
        a_unscaled = _matmul(_matmul(transform, core), inverse)
        p_unscaled = _matmul(_transpose(inverse), inverse)
        a_matrix = [[denominator * value for value in row] for row in a_unscaled]
        p0 = [[value / denominator for value in row] for row in p_unscaled]
        q_exact = [
            [
                -(
                    sum(
                        (
                            a_matrix[k][row] * p0[k][column] + p0[row][k] * a_matrix[k][column]
                            for k in range(2)
                        ),
                        Fraction(0),
                    )
                )
                for column in range(2)
            ]
            for row in range(2)
        ]
        if any(value.denominator != 1 for row in q_exact for value in row):
            continue
        q_matrix = [[int(value) for value in row] for row in q_exact]
        q_det = q_matrix[0][0] * q_matrix[1][1] - q_matrix[0][1] * q_matrix[1][0]
        if q_matrix[0][1] == q_matrix[1][0] and q_matrix[0][0] > 0 and q_det > 0:
            break
    else:
        raise RuntimeError("failed to construct a positive-definite Lyapunov equation")

    p11_expected, p12_expected, p22_expected = (
        p0[0][0],
        p0[0][1],
        p0[1][1],
    )
    p11, p12, p22 = _lyapunov_solution(a_matrix, q_matrix)
    if (p11, p12, p22) != (p11_expected, p12_expected, p22_expected):
        raise RuntimeError("constructed Lyapunov solution is not unique as expected")
    p_matrix = [[p11, p12], [p12, p22]]
    determinant = p11 * p22 - p12 * p12
    if p11 <= 0 or determinant <= 0:
        raise RuntimeError("constructed Lyapunov solution is not positive definite")
    p_text = _matrix_text(p_matrix)
    minors = [fraction_text(p11), fraction_text(determinant)]
    zero_matrix = [["0", "0"], ["0", "0"]]
    answer = {
        "P": p_text,
        "symmetry": True,
        "positive_definite": True,
        "sylvester_minors": minors,
        "lyapunov_residual": zero_matrix,
    }
    inputs = {
        "A": [[int(value) for value in row] for row in a_matrix],
        "Q": [[int(value) for value in row] for row in q_matrix],
    }
    spec = {
        "spec_version": 1,
        "task_type": "lyapunov_stability",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_LYAPUNOV_FIELDS)},
    }
    a_value, b_value = a_matrix[0]
    c_value, d_value = a_matrix[1]
    coefficient_matrix = [
        [2 * a_value, 2 * c_value, Fraction(0)],
        [b_value, a_value + d_value, c_value],
        [Fraction(0), 2 * b_value, 2 * d_value],
    ]
    rhs = [-q_matrix[0][0], -q_matrix[0][1], -q_matrix[1][1]]
    steps = (
        step_text(
            "lyapunov_linear_system",
            coefficient_matrix=_matrix_text(coefficient_matrix),
            rhs=[fraction_text(value) for value in rhs],
            solution=[fraction_text(p11), fraction_text(p12), fraction_text(p22)],
        ),
        step_text(
            "symmetry_sylvester",
            symmetry=True,
            positive_definite=True,
            sylvester_minors=minors,
        ),
        step_text("residual_check", lyapunov_residual=zero_matrix),
    )
    structure_key = f"lyapunov_stability:A={json_answer(inputs['A'])}:Q={json_answer(inputs['Q'])}"
    return spec, json_answer(answer), steps, structure_key


def _lyapunov_matrix_text(matrix: list[list[int]]) -> str:
    return "(" + ", ".join(str(tuple(row)) for row in matrix) + ")"


def _lyapunov_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        "Consider the continuous-time linear system x' = A x with "
        f"A = {_lyapunov_matrix_text(values['A'])}. For the symmetric positive-definite "
        f"integer matrix Q = {_lyapunov_matrix_text(values['Q'])}, find the unique "
        "symmetric positive-definite rational matrix P satisfying the Lyapunov "
        f"equation A^T P + P A = -Q. {_LYAPUNOV_OUTPUT}"
    )


def _lyapunov_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        "A stable two-state feedback loop has state matrix "
        f"A = {_lyapunov_matrix_text(values['A'])}. An energy certificate is sought "
        "for the quadratic storage function associated with the symmetric "
        f"positive-definite design matrix Q = {_lyapunov_matrix_text(values['Q'])}. "
        "Determine the rational certificate matrix P for which A^T P + P A = -Q, "
        f"and record its symmetry, positivity, and residual data. {_LYAPUNOV_OUTPUT}"
    )


Poly = dict[tuple[int, int], Fraction]


def _poly_clean(terms: Poly) -> Poly:
    return {powers: coefficient for powers, coefficient in terms.items() if coefficient}


def _poly_add_scaled(target: Poly, source: Poly, scale: Fraction) -> None:
    for powers, coefficient in source.items():
        target[powers] = target.get(powers, Fraction(0)) + scale * coefficient
    for powers in list(target):
        if not target[powers]:
            del target[powers]


def _poly_terms_json(terms: Poly) -> list[list[object]]:
    return [
        [fraction_text(terms[powers]), [powers[0], powers[1]]]
        for powers in sorted(terms)
        if terms[powers]
    ]


def _transport_solution(
    c_value: Fraction,
    g_coefficients: list[Fraction],
    f_terms: Poly,
) -> Poly:
    solution: Poly = {}
    for degree, coefficient in enumerate(g_coefficients):
        if not coefficient:
            continue
        for t_power in range(degree + 1):
            powers = (degree - t_power, t_power)
            contribution = coefficient * math.comb(degree, t_power) * ((-c_value) ** t_power)
            solution[powers] = solution.get(powers, Fraction(0)) + contribution
    for (x_power, t_power), coefficient in sorted(f_terms.items()):
        for shifted_power in range(x_power + 1):
            beta = Fraction(
                math.factorial(t_power) * math.factorial(shifted_power),
                math.factorial(t_power + shifted_power + 1),
            )
            contribution = (
                coefficient
                * math.comb(x_power, shifted_power)
                * ((-c_value) ** shifted_power)
                * beta
            )
            powers = (x_power - shifted_power, t_power + shifted_power + 1)
            solution[powers] = solution.get(powers, Fraction(0)) + contribution
    return _poly_clean(solution)


def _transport_residual(
    solution: Poly,
    c_value: Fraction,
    f_terms: Poly,
) -> Poly:
    residual: Poly = {}
    for (x_power, t_power), coefficient in solution.items():
        if t_power:
            powers = (x_power, t_power - 1)
            residual[powers] = residual.get(powers, Fraction(0)) + coefficient * t_power
        if x_power:
            powers = (x_power - 1, t_power)
            residual[powers] = residual.get(powers, Fraction(0)) + c_value * coefficient * x_power
    _poly_add_scaled(residual, f_terms, Fraction(-1))
    return _poly_clean(residual)


def _transport_initial(
    solution: Poly,
    g_coefficients: list[Fraction],
) -> Poly:
    initial: Poly = {}
    for (x_power, t_power), coefficient in solution.items():
        if t_power == 0:
            initial[(x_power, 0)] = initial.get((x_power, 0), Fraction(0)) + coefficient
    for x_power, coefficient in enumerate(g_coefficients):
        initial[(x_power, 0)] = initial.get((x_power, 0), Fraction(0)) - coefficient
    return _poly_clean(initial)


def _poly_evaluate(terms: Poly, x_value: Fraction, t_value: Fraction) -> Fraction:
    return sum(
        (
            coefficient * (x_value**x_power) * (t_value**t_power)
            for (x_power, t_power), coefficient in terms.items()
        ),
        Fraction(0),
    )


def _poly_terms_from_g(g_coefficients: list[Fraction]) -> Poly:
    return {(power, 0): coefficient for power, coefficient in enumerate(g_coefficients)}


def _random_fraction_between(
    rng: random.Random,
    lower: Fraction,
    upper: Fraction,
    *,
    max_denominator: int,
) -> Fraction:
    denominator = rng.randint(1, max_denominator)
    minimum = math.ceil(lower * denominator)
    maximum = math.floor(upper * denominator)
    if minimum > maximum:
        return lower
    return Fraction(rng.randint(minimum, maximum), denominator)


def _transport_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    c_bound = 1 + difficulty // 3
    c_value = _random_fraction_between(
        rng,
        Fraction(-c_bound),
        Fraction(c_bound),
        max_denominator=1 + difficulty // 3,
    )
    if c_value == 0:
        c_value = Fraction(1)
    g_degree = min(1 + difficulty // 2, 6)
    coefficient_bound = 2 + difficulty
    g_coefficients = [
        Fraction(rng.randint(-coefficient_bound, coefficient_bound)) for _ in range(g_degree)
    ]
    g_coefficients.append(Fraction(rng.randint(1, coefficient_bound)))
    x_degree = min(1 + difficulty // 3, 5)
    t_degree = min(difficulty // 3, 4)
    term_count = min(1 + difficulty // 2, 7)
    f_terms: Poly = {}
    for _ in range(term_count):
        powers = (rng.randint(0, x_degree), rng.randint(0, t_degree))
        coefficient = Fraction(rng.randint(-coefficient_bound, coefficient_bound))
        if coefficient:
            f_terms[powers] = f_terms.get(powers, Fraction(0)) + coefficient
    if not f_terms:
        f_terms[(0, 0)] = Fraction(1)
    f_terms = _poly_clean(f_terms)
    point_count = min(1 + difficulty // 3, 5)
    evaluation_points: list[list[Fraction]] = []
    for _ in range(point_count):
        x_value = _random_fraction_between(
            rng,
            Fraction(-coefficient_bound),
            Fraction(coefficient_bound),
            max_denominator=1 + difficulty // 4,
        )
        t_value = _random_fraction_between(
            rng,
            Fraction(0),
            Fraction(coefficient_bound),
            max_denominator=1 + difficulty // 4,
        )
        evaluation_points.append([x_value, t_value])

    solution = _transport_solution(c_value, g_coefficients, f_terms)
    residual = _transport_residual(solution, c_value, f_terms)
    initial = _transport_initial(solution, g_coefficients)
    if residual or initial:
        raise RuntimeError("characteristic transport solution failed substitution checks")
    evaluations = [
        _poly_evaluate(solution, x_value, t_value) for x_value, t_value in evaluation_points
    ]
    answer = {
        "solution_terms": _poly_terms_json(solution),
        "residual_terms": [],
        "initial_terms": [],
        "evaluations": [fraction_text(value) for value in evaluations],
    }
    f_terms_json = _poly_terms_json(f_terms)
    inputs = {
        "c": _fraction_input(c_value),
        "g": [_fraction_input(value) for value in g_coefficients],
        "f_terms": f_terms_json,
        "evaluation_points": [
            [_fraction_input(x_value), _fraction_input(t_value)]
            for x_value, t_value in evaluation_points
        ],
    }
    spec = {
        "spec_version": 1,
        "task_type": "transport_pde",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_TRANSPORT_FIELDS)},
    }
    steps = (
        step_text("characteristic_solution", solution_terms=_poly_terms_json(solution)),
        step_text(
            "residual_initial_checks",
            residual_terms=[],
            initial_terms=[],
        ),
        step_text("point_evaluations", evaluations=answer["evaluations"]),
    )
    structure_key = f"transport_pde:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _monomial_text(x_power: int, t_power: int) -> str:
    factors = []
    if x_power:
        factors.append("x" if x_power == 1 else f"x^{x_power}")
    if t_power:
        factors.append("t" if t_power == 1 else f"t^{t_power}")
    return "*".join(factors)


def _polynomial_text(terms: Poly) -> str:
    rendered: list[str] = []
    for (x_power, t_power), coefficient in sorted(terms.items()):
        if not coefficient:
            continue
        monomial = _monomial_text(x_power, t_power)
        if not monomial:
            rendered.append(fraction_text(coefficient))
        elif coefficient == 1:
            rendered.append(monomial)
        elif coefficient == -1:
            rendered.append(f"-{monomial}")
        else:
            rendered.append(f"{fraction_text(coefficient)}*{monomial}")
    if not rendered:
        return "0"
    result = rendered[0]
    for term in rendered[1:]:
        if term.startswith("-"):
            result += f" - {term[1:]}"
        else:
            result += f" + {term}"
    return result


def _point_text(points: list[list[int | str]]) -> str:
    return ", ".join(f"({point[0]}, {point[1]})" for point in points)


def _transport_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    g_terms = _poly_terms_from_g([Fraction(value) for value in values["g"]])
    f_terms = {
        (int(powers[0]), int(powers[1])): Fraction(coefficient)
        for coefficient, powers in values["f_terms"]
    }
    return (
        "Solve the first-order transport equation u_t + c*u_x = f(x,t) with the "
        f"initial condition u(x,0) = g(x), where c = {values['c']}, "
        f"g(x) = {_polynomial_text(g_terms)}, and f(x,t) = {_polynomial_text(f_terms)}. "
        "Use the method of characteristics to obtain the exact polynomial solution. "
        "Evaluate it at the following (x,t) points in the order listed: "
        f"{_point_text(values['evaluation_points'])}. {_TRANSPORT_OUTPUT}"
    )


def _transport_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    g_terms = _poly_terms_from_g([Fraction(value) for value in values["g"]])
    f_terms = {
        (int(powers[0]), int(powers[1])): Fraction(coefficient)
        for coefficient, powers in values["f_terms"]
    }
    return (
        "A scalar profile is carried along a one-dimensional channel. Its density "
        "u(x,t) obeys u_t + c*u_x = f(x,t), with c = "
        f"{values['c']}. Initially the profile is g(x) = {_polynomial_text(g_terms)}, "
        f"and the source term is f(x,t) = {_polynomial_text(f_terms)}. Follow the "
        "characteristic solution from the initial profile, then report its values "
        "at the requested space-time points in this order: "
        f"{_point_text(values['evaluation_points'])}. {_TRANSPORT_OUTPUT}"
    )


def _iterate_map(
    map_type: str,
    parameter: Fraction,
    x_value: Fraction,
) -> Fraction:
    if map_type == "tent":
        if x_value <= Fraction(1, 2):
            return parameter * x_value
        return parameter * (1 - x_value)
    return parameter * x_value * (1 - x_value)


def _map_derivative(
    map_type: str,
    parameter: Fraction,
    x_value: Fraction,
) -> Fraction:
    if map_type == "tent":
        return parameter if x_value <= Fraction(1, 2) else -parameter
    return parameter * (1 - 2 * x_value)


def _detect_period(orbit: list[Fraction]) -> tuple[int | None, int | None]:
    seen: dict[Fraction, int] = {}
    for index, value in enumerate(orbit):
        if value in seen:
            start = seen[value]
            return start, index - start
        seen[value] = index
    return None, None


def _orbit_answer(
    map_type: str,
    parameter: Fraction,
    x0: Fraction,
    steps: int,
) -> dict[str, object]:
    orbit = [x0]
    derivative_factors: list[Fraction] = []
    for _ in range(steps):
        current = orbit[-1]
        derivative_factors.append(_map_derivative(map_type, parameter, current))
        orbit.append(_iterate_map(map_type, parameter, current))
    periodic_start, period = _detect_period(orbit)
    multiplier: Fraction | None = None
    if periodic_start is not None and period is not None:
        multiplier = Fraction(1)
        for factor in derivative_factors[periodic_start : periodic_start + period]:
            multiplier *= factor
    return {
        "orbit": [fraction_text(value) for value in orbit],
        "periodic_start": periodic_start,
        "period": period,
        "multiplier": None if multiplier is None else fraction_text(multiplier),
        "derivative_factors": [fraction_text(value) for value in derivative_factors],
    }


def _map_steps(
    rng: random.Random,
    map_type: str,
    difficulty: int,
) -> int:
    if map_type == "quadratic":
        high = min(3, 1 + difficulty // 3)
        return rng.randint(max(1, high - 1), high)
    high = min(10, 3 + difficulty)
    return rng.randint(max(1, high - 4), high)


def _periodic_orbit_inputs(
    rng: random.Random,
    map_type: str,
    difficulty: int,
) -> tuple[Fraction, Fraction, int]:
    max_denominator = 2 + difficulty // 2
    if map_type == "tent":
        choice = rng.randrange(4)
        if choice == 0:
            parameter = _random_fraction_between(
                rng,
                Fraction(0),
                Fraction(2),
                max_denominator=max_denominator,
            )
            x0 = Fraction(0)
        elif choice == 1:
            parameter = _random_fraction_between(
                rng,
                Fraction(1),
                Fraction(2),
                max_denominator=max_denominator,
            )
            x0 = parameter / (1 + parameter)
        elif choice == 2:
            parameter = _random_fraction_between(
                rng,
                Fraction(1),
                Fraction(2),
                max_denominator=max_denominator,
            )
            if parameter == 1:
                parameter = Fraction(3, 2)
            x0 = parameter / (1 + parameter * parameter)
        else:
            parameter = Fraction(2)
            x0 = Fraction(2, 7)
    else:
        choice = rng.randrange(3)
        if choice == 0:
            parameter = _random_fraction_between(
                rng,
                Fraction(1),
                Fraction(4),
                max_denominator=max_denominator,
            )
            x0 = Fraction(0)
        elif choice == 1:
            parameter = _random_fraction_between(
                rng,
                Fraction(1),
                Fraction(4),
                max_denominator=max_denominator,
            )
            x0 = 1 - Fraction(1, 1) / parameter
        else:
            ratio = _random_fraction_between(
                rng,
                Fraction(1),
                Fraction(5, 2),
                max_denominator=max_denominator,
            )
            if ratio == 1:
                ratio = Fraction(3, 2)
            parameter = ratio + 1 + Fraction(1, 1) / ratio
            x0 = (1 + ratio) / (1 + ratio + ratio * ratio)
    return parameter, x0, _map_steps(rng, map_type, difficulty)


def _nonperiodic_orbit_inputs(
    rng: random.Random,
    map_type: str,
    difficulty: int,
) -> tuple[Fraction, Fraction, int]:
    parameter_denominator = min(24, 8 + difficulty)
    initial_denominator = parameter_denominator + 12
    steps = _map_steps(rng, map_type, difficulty)
    for _ in range(128):
        if map_type == "tent":
            parameter = _random_fraction_between(
                rng,
                Fraction(1, 2),
                Fraction(3, 2),
                max_denominator=parameter_denominator,
            )
            if parameter in (0, 1):
                continue
        else:
            parameter = _random_fraction_between(
                rng,
                Fraction(1),
                Fraction(4),
                max_denominator=parameter_denominator,
            )
        x0 = _random_fraction_between(
            rng,
            Fraction(1, 20),
            Fraction(19, 20),
            max_denominator=initial_denominator,
        )
        orbit = [x0]
        for _ in range(steps):
            orbit.append(_iterate_map(map_type, parameter, orbit[-1]))
        if _detect_period(orbit) == (None, None):
            return parameter, x0, steps
    if map_type == "tent":
        return Fraction(3, 2), Fraction(1, 3), steps
    return Fraction(2), Fraction(1, 5), steps


def _interval_map_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    map_type = "tent" if rng.randrange(2) == 0 else "quadratic"
    periodic = rng.random() < 0.5
    if periodic:
        parameter, x0, steps = _periodic_orbit_inputs(rng, map_type, difficulty)
        answer = _orbit_answer(map_type, parameter, x0, steps)
        if answer["periodic_start"] is None:
            parameter, x0 = Fraction(2), Fraction(2, 7) if map_type == "tent" else Fraction(0)
            answer = _orbit_answer(map_type, parameter, x0, steps)
    else:
        parameter, x0, steps = _nonperiodic_orbit_inputs(rng, map_type, difficulty)
        answer = _orbit_answer(map_type, parameter, x0, steps)
        if answer["periodic_start"] is not None:
            raise RuntimeError("nonperiodic interval-map construction became periodic")
    if map_type == "tent" and (parameter > 2 or not 0 <= x0 <= 1):
        raise RuntimeError("tent-map inputs are outside the stated domain")
    inputs = {
        "map_type": map_type,
        "r": _fraction_input(parameter),
        "x0": _fraction_input(x0),
        "steps": steps,
    }
    spec = {
        "spec_version": 1,
        "task_type": "interval_map",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_INTERVAL_FIELDS)},
    }
    steps_text = (
        step_text("orbit_iteration", orbit=answer["orbit"]),
        step_text(
            "periodic_detection",
            periodic_start=answer["periodic_start"],
            period=answer["period"],
        ),
        step_text(
            "orbit_multiplier",
            derivative_factors=answer["derivative_factors"],
            multiplier=answer["multiplier"],
        ),
    )
    structure_key = (
        f"interval_map:type={map_type}:r={fraction_text(parameter)}"
        f":x0={fraction_text(x0)}:steps={steps}"
    )
    return spec, json_answer(answer), steps_text, structure_key


def _map_formula(map_type: str, parameter: Fraction) -> str:
    parameter_text = fraction_text(parameter)
    if map_type == "tent":
        return (
            f"T(x) = {parameter_text}*x for x <= 1/2 and T(x) = {parameter_text}*(1-x) for x > 1/2"
        )
    return f"T(x) = {parameter_text}*x*(1-x)"


def _interval_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    parameter = Fraction(values["r"])
    map_type = values["map_type"]
    return (
        f"Consider the one-dimensional {map_type} map defined by "
        f"{_map_formula(map_type, parameter)}. Start at x_0 = {values['x0']} and "
        f"iterate {values['steps']} times, recording x_0 through x_{values['steps']}. "
        f"{_INTERVAL_OUTPUT}"
    )


def _interval_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    parameter = Fraction(values["r"])
    map_type = values["map_type"]
    return (
        f"A normalized state is repeatedly updated by a {map_type} rule: "
        f"{_map_formula(map_type, parameter)}. Beginning with x_0 = {values['x0']}, "
        f"perform {values['steps']} updates and record the complete orbit including "
        f"the initial state. {_INTERVAL_OUTPUT}"
    )


@register_generator
class LyapunovStabilityGenerator(L3SpecGenerator):
    generator_id = "msc34_lyapunov_stability_v1"
    verifier_id = "msc34_lyapunov_stability_verifier_v1"
    msc_codes = ("34D20",)
    msc_primary = "34"
    branch_name = "lyapunov_stability"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc34_lyapunov_stability_family"
    seed_scope = "msc34_lyapunov_stability_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _lyapunov_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _lyapunov_symbolic(spec)


@register_generator
class LyapunovStabilityWordProblemGenerator(LyapunovStabilityGenerator):
    generator_id = "msc34_lyapunov_stability_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _lyapunov_word(spec)


@register_generator
class TransportPdeGenerator(L3SpecGenerator):
    generator_id = "msc35_transport_pde_v1"
    verifier_id = "msc35_transport_pde_verifier_v1"
    msc_codes = ("35F10",)
    msc_primary = "35"
    branch_name = "transport_pde"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc35_transport_pde_family"
    seed_scope = "msc35_transport_pde_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _transport_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _transport_symbolic(spec)


@register_generator
class TransportPdeWordProblemGenerator(TransportPdeGenerator):
    generator_id = "msc35_transport_pde_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _transport_word(spec)


@register_generator
class IntervalMapGenerator(L3SpecGenerator):
    generator_id = "msc37_interval_map_v1"
    verifier_id = "msc37_interval_map_verifier_v1"
    msc_codes = ("37E05",)
    msc_primary = "37"
    branch_name = "interval_map"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc37_interval_map_family"
    seed_scope = "msc37_interval_map_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _interval_map_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _interval_symbolic(spec)


@register_generator
class IntervalMapWordProblemGenerator(IntervalMapGenerator):
    generator_id = "msc37_interval_map_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _interval_word(spec)


# Convenient aliases for callers that use the all-capitals PDE spelling.
TransportPDEGenerator = TransportPdeGenerator
TransportPDEWordProblemGenerator = TransportPdeWordProblemGenerator
