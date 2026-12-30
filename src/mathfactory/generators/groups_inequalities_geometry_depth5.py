from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_LINEAR_GROUP_PRIMES = (2, 3, 5, 7, 11)
_INEQUALITY_POLYNOMIALS = ("square", "fourth")

_LINEAR_GROUP_OUTPUT = (
    "Return a JSON object with exactly the keys gl_order, sl_order, "
    "determinant_mod_p, inverse_mod_p, and multiplicative_order. The two group "
    "orders are integers. determinant_mod_p is the least nonnegative residue of "
    "det(A) modulo p. inverse_mod_p is the n by n inverse matrix with entries "
    "reduced to least nonnegative residues modulo p, or null when A is singular. "
    "multiplicative_order is the least positive integer k with A^k equal to the "
    "identity over F_p, or null when A is singular."
)

_ANALYTIC_INEQUALITY_OUTPUT = (
    "Return a JSON object with exactly the keys weighted_arithmetic_mean, "
    "weighted_harmonic_mean, cauchy_schwarz_deficit, jensen_value, "
    "jensen_at_mean, jensen_gap, and jensen_holds. Write every rational value as "
    "a canonical rational string (an integer string when the denominator is 1). "
    "The Cauchy-Schwarz deficit is (sum_i u_i^2)(sum_i v_i^2) - (sum_i u_i v_i)^2, "
    "the Jensen value is the weighted mean of f(x_i), and jensen_holds says "
    "whether jensen_value is at least f(weighted_arithmetic_mean)."
)

_REFLECTION_ISOMETRY_OUTPUT = (
    "Return a JSON object with exactly the keys rotation_matrix, "
    "reflection_matrix, composition_matrix, determinant, orientation_preserving, "
    "transformed_points, fixed_space_basis, and fixed_dimension. Matrix entries, "
    "point coordinates, and basis-vector coordinates are canonical rational "
    "strings. composition_matrix is H R, determinant is det(H R) as an integer, "
    "and orientation_preserving records whether that determinant is positive. "
    "fixed_space_basis is a list of independent integer direction vectors spanning "
    "the exact solution space of M v = v, and transformed_points contains M p for "
    "each supplied point p in the stated order."
)


def _rational_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _fraction_list_text(values: list[int | str]) -> str:
    return "(" + ", ".join(str(value) for value in values) + ")"


def _integer_list_text(values: list[int]) -> str:
    return "(" + ", ".join(str(value) for value in values) + ")"


def _matrix_text(matrix: list[list[int]]) -> str:
    return json_answer(matrix)


def _determinant_mod(matrix: list[list[int]], p: int) -> int:
    size = len(matrix)
    if size == 2:
        return (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) % p
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    ) % p


def _identity_mod(size: int, p: int) -> list[list[int]]:
    return [[1 if row == column else 0 for column in range(size)] for row in range(size)]


def _matrix_multiply_mod(
    left: list[list[int]],
    right: list[list[int]],
    p: int,
) -> list[list[int]]:
    size = len(left)
    return [
        [
            sum(left[row][inner] * right[inner][column] for inner in range(size)) % p
            for column in range(size)
        ]
        for row in range(size)
    ]


def _matrix_power_mod(
    matrix: list[list[int]],
    exponent: int,
    p: int,
) -> list[list[int]]:
    size = len(matrix)
    result = _identity_mod(size, p)
    base = [[entry % p for entry in row] for row in matrix]
    remaining = exponent
    while remaining:
        if remaining & 1:
            result = _matrix_multiply_mod(result, base, p)
        base = _matrix_multiply_mod(base, base, p)
        remaining >>= 1
    return result


def _inverse_mod(matrix: list[list[int]], p: int) -> list[list[int]] | None:
    size = len(matrix)
    augmented = [
        [entry % p for entry in matrix[row]] + [1 if row == column else 0 for column in range(size)]
        for row in range(size)
    ]
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if augmented[row][column]),
            None,
        )
        if pivot is None:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        pivot_inverse = pow(pivot_value, p - 2, p)
        augmented[column] = [(entry * pivot_inverse) % p for entry in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    (entry - factor * pivot_entry) % p
                    for entry, pivot_entry in zip(
                        augmented[row],
                        augmented[column],
                        strict=True,
                    )
                ]
    return [row[size:] for row in augmented]


def _prime_factors(value: int) -> tuple[int, ...]:
    factors: list[int] = []
    remaining = value
    divisor = 2
    while divisor * divisor <= remaining:
        if remaining % divisor == 0:
            factors.append(divisor)
            while remaining % divisor == 0:
                remaining //= divisor
        divisor = 3 if divisor == 2 else divisor + 2
    if remaining > 1:
        factors.append(remaining)
    return tuple(factors)


def _multiplicative_order(
    matrix: list[list[int]],
    p: int,
    group_order: int,
) -> int | None:
    if _determinant_mod(matrix, p) == 0:
        return None
    order = group_order
    for prime in _prime_factors(group_order):
        while order % prime == 0:
            candidate = order // prime
            if _matrix_power_mod(matrix, candidate, p) != _identity_mod(len(matrix), p):
                break
            order = candidate
    return order


def _linear_group_parameters(
    rng: random.Random,
    difficulty: int,
) -> tuple[int, int, int]:
    if difficulty <= 2:
        prime_bound = 3
    elif difficulty <= 4:
        prime_bound = 5
    elif difficulty <= 7:
        prime_bound = 7
    else:
        prime_bound = 11
    prime = rng.choice(tuple(value for value in _LINEAR_GROUP_PRIMES if value <= prime_bound))
    if difficulty <= 3:
        size = 2
    elif difficulty <= 6:
        size = rng.choice((2, 3))
    else:
        size = 3
    entry_bound = 2 + difficulty
    return size, prime, entry_bound


def _jittered_residue(residue: int, prime: int, rng: random.Random) -> int:
    return residue + prime * rng.randint(-1, 1)


def _singular_matrix(
    rng: random.Random,
    size: int,
    prime: int,
) -> list[list[int]]:
    if size == 2:
        first = [rng.randrange(prime) for _ in range(2)]
        while not any(first):
            first = [rng.randrange(prime) for _ in range(2)]
        factor = rng.randrange(prime)
        rows = [first, [(factor * entry) % prime for entry in first]]
    else:
        first = [rng.randrange(prime) for _ in range(3)]
        second = [rng.randrange(prime) for _ in range(3)]
        first_factor = rng.randrange(prime)
        second_factor = rng.randrange(prime)
        third = [
            (first_factor * first[index] + second_factor * second[index]) % prime
            for index in range(3)
        ]
        rows = [first, second, third]
    return [[_jittered_residue(entry, prime, rng) for entry in row] for row in rows]


def _nonsingular_matrix(
    rng: random.Random,
    size: int,
    prime: int,
    entry_bound: int,
) -> list[list[int]]:
    for _ in range(80):
        matrix = [
            [rng.randint(-entry_bound, entry_bound) for _ in range(size)] for _ in range(size)
        ]
        if _determinant_mod(matrix, prime):
            return matrix
    return [[1 if row == column else 0 for column in range(size)] for row in range(size)]


def _linear_group_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    size, prime, entry_bound = _linear_group_parameters(rng, difficulty)
    if rng.random() < 0.42:
        matrix = _singular_matrix(rng, size, prime)
    else:
        matrix = _nonsingular_matrix(rng, size, prime, entry_bound)

    gl_order = math.prod(prime**size - prime**index for index in range(size))
    sl_order = gl_order // (prime - 1)
    determinant = _determinant_mod(matrix, prime)
    inverse = _inverse_mod(matrix, prime)
    order = _multiplicative_order(matrix, prime, gl_order)

    answer = {
        "gl_order": gl_order,
        "sl_order": sl_order,
        "determinant_mod_p": determinant,
        "inverse_mod_p": inverse,
        "multiplicative_order": order,
    }
    spec = {
        "spec_version": 1,
        "task_type": "linear_group",
        "inputs": {"n": size, "p": prime, "A": matrix},
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "gl_order",
                "sl_order",
                "determinant_mod_p",
                "inverse_mod_p",
                "multiplicative_order",
            ],
        },
    }
    steps = (
        step_text(
            "group_order_formula",
            n=size,
            p=prime,
            gl_order=gl_order,
            sl_order=sl_order,
        ),
        step_text(
            "determinant_inverse",
            determinant_mod_p=determinant,
            inverse_mod_p=inverse,
        ),
        step_text("multiplicative_order", multiplicative_order=order),
    )
    structure_key = f"linear_group:n={size}:p={prime}:A={json_answer(matrix)}"
    return spec, json_answer(answer), steps, structure_key


def _positive_rational(
    rng: random.Random, numerator_bound: int, denominator_bound: int
) -> Fraction:
    return Fraction(
        rng.randint(1, numerator_bound),
        rng.randint(1, denominator_bound),
    )


def _analytic_inequality_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    value_count = rng.randint(2, min(8, 2 + difficulty // 2))
    vector_dimension = rng.randint(2, min(8, 2 + difficulty // 2))
    numerator_bound = 3 + 2 * difficulty
    denominator_bound = 1 + difficulty
    weight_bound = 1 + difficulty
    entry_bound = 2 + difficulty

    x_values = [
        _positive_rational(rng, numerator_bound, denominator_bound) for _ in range(value_count)
    ]
    weights = [rng.randint(1, weight_bound) for _ in range(value_count)]
    u_vector = [rng.randint(-entry_bound, entry_bound) for _ in range(vector_dimension)]
    v_vector = [rng.randint(-entry_bound, entry_bound) for _ in range(vector_dimension)]
    polynomial = rng.choice(_INEQUALITY_POLYNOMIALS)

    x_inputs = [_rational_input(value) for value in x_values]
    weight_total = sum(weights)
    arithmetic_mean = (
        sum(
            (weight * value for weight, value in zip(weights, x_values, strict=True)),
            Fraction(0),
        )
        / weight_total
    )
    harmonic_mean = Fraction(weight_total) / sum(
        (Fraction(weight) / value for weight, value in zip(weights, x_values, strict=True)),
        Fraction(0),
    )
    u_square_sum = sum(value * value for value in u_vector)
    v_square_sum = sum(value * value for value in v_vector)
    dot_product = sum(left * right for left, right in zip(u_vector, v_vector, strict=True))
    cauchy_deficit = u_square_sum * v_square_sum - dot_product * dot_product
    power = 2 if polynomial == "square" else 4
    jensen_value = (
        sum(
            (weight * value**power for weight, value in zip(weights, x_values, strict=True)),
            Fraction(0),
        )
        / weight_total
    )
    jensen_at_mean = arithmetic_mean**power
    jensen_gap = jensen_value - jensen_at_mean
    jensen_holds = jensen_gap >= 0

    answer = {
        "weighted_arithmetic_mean": fraction_text(arithmetic_mean),
        "weighted_harmonic_mean": fraction_text(harmonic_mean),
        "cauchy_schwarz_deficit": fraction_text(Fraction(cauchy_deficit)),
        "jensen_value": fraction_text(jensen_value),
        "jensen_at_mean": fraction_text(jensen_at_mean),
        "jensen_gap": fraction_text(jensen_gap),
        "jensen_holds": jensen_holds,
    }
    spec = {
        "spec_version": 1,
        "task_type": "analytic_inequality",
        "inputs": {
            "x": x_inputs,
            "weights": weights,
            "u": u_vector,
            "v": v_vector,
            "polynomial": polynomial,
        },
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "weighted_arithmetic_mean",
                "weighted_harmonic_mean",
                "cauchy_schwarz_deficit",
                "jensen_value",
                "jensen_at_mean",
                "jensen_gap",
                "jensen_holds",
            ],
        },
    }
    steps = (
        step_text(
            "weighted_means",
            weighted_arithmetic_mean=answer["weighted_arithmetic_mean"],
            weighted_harmonic_mean=answer["weighted_harmonic_mean"],
        ),
        step_text(
            "cauchy_schwarz_deficit",
            cauchy_schwarz_deficit=answer["cauchy_schwarz_deficit"],
        ),
        step_text(
            "jensen_gap",
            jensen_value=answer["jensen_value"],
            jensen_at_mean=answer["jensen_at_mean"],
            jensen_gap=answer["jensen_gap"],
            jensen_holds=jensen_holds,
        ),
    )
    structure_key = (
        "analytic_inequality:"
        f"x={json_answer(x_inputs)}:weights={json_answer(weights)}:"
        f"u={json_answer(u_vector)}:v={json_answer(v_vector)}:"
        f"polynomial={polynomial}"
    )
    return spec, json_answer(answer), steps, structure_key


def _primitive_triples(max_hypotenuse: int) -> tuple[tuple[int, int, int], ...]:
    triples: set[tuple[int, int, int]] = set()
    n_value = 1
    while 2 * (n_value + 1) ** 2 + 1 <= max_hypotenuse + 2 * n_value + 2:
        for m_value in range(n_value + 1, n_value + 80):
            hypotenuse = m_value * m_value + n_value * n_value
            if hypotenuse > max_hypotenuse:
                break
            if (m_value - n_value) % 2 == 0:
                continue
            if math.gcd(m_value, n_value) != 1:
                continue
            first = m_value * m_value - n_value * n_value
            second = 2 * m_value * n_value
            triples.add((first, second, hypotenuse))
        n_value += 1
        if n_value > max_hypotenuse:
            break
    return tuple(sorted(triples, key=lambda triple: (triple[2], triple[0], triple[1])))


def _identity_fraction(size: int) -> list[list[Fraction]]:
    return [[Fraction(1 if row == column else 0) for column in range(size)] for row in range(size)]


def _fraction_matrix_multiply(
    left: list[list[Fraction]],
    right: list[list[Fraction]],
) -> list[list[Fraction]]:
    size = len(left)
    return [
        [
            sum((left[row][inner] * right[inner][column] for inner in range(size)), Fraction(0))
            for column in range(size)
        ]
        for row in range(size)
    ]


def _fraction_determinant(matrix: list[list[Fraction]]) -> Fraction:
    size = len(matrix)
    if size == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def _nullspace_basis(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    row_count = len(matrix)
    column_count = len(matrix[0])
    reduced = [row[:] for row in matrix]
    pivot_columns: list[int] = []
    pivot_row = 0
    for column in range(column_count):
        selected = next(
            (row for row in range(pivot_row, row_count) if reduced[row][column]),
            None,
        )
        if selected is None:
            continue
        reduced[pivot_row], reduced[selected] = reduced[selected], reduced[pivot_row]
        pivot_value = reduced[pivot_row][column]
        reduced[pivot_row] = [entry / pivot_value for entry in reduced[pivot_row]]
        for row in range(row_count):
            if row == pivot_row:
                continue
            factor = reduced[row][column]
            if factor:
                reduced[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(
                        reduced[row],
                        reduced[pivot_row],
                        strict=True,
                    )
                ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == row_count:
            break

    free_columns = [column for column in range(column_count) if column not in pivot_columns]
    basis: list[list[Fraction]] = []
    for free_column in free_columns:
        vector = [Fraction(0) for _ in range(column_count)]
        vector[free_column] = Fraction(1)
        for row, pivot_column in enumerate(pivot_columns):
            vector[pivot_column] = -reduced[row][free_column]
        basis.append(_primitive_integer_direction(vector))
    return basis


def _primitive_integer_direction(vector: list[Fraction]) -> list[Fraction]:
    denominator_lcm = 1
    for value in vector:
        denominator_lcm = math.lcm(denominator_lcm, value.denominator)
    integer_vector = [int(value * denominator_lcm) for value in vector]
    divisor = 0
    for value in integer_vector:
        divisor = math.gcd(divisor, abs(value))
    if divisor:
        integer_vector = [value // divisor for value in integer_vector]
    for value in integer_vector:
        if value:
            if value < 0:
                integer_vector = [-entry for entry in integer_vector]
            break
    return [Fraction(value) for value in integer_vector]


def _fixed_space_basis(
    composition: list[list[Fraction]],
) -> list[list[Fraction]]:
    size = len(composition)
    equations = [
        [composition[row][column] - (1 if row == column else 0) for column in range(size)]
        for row in range(size)
    ]
    return _nullspace_basis(equations)


def _reflection_matrices(
    dimension: int,
    triple: tuple[int, int, int],
    normal: list[int],
) -> tuple[list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]:
    leg_a, leg_b, hypotenuse = triple
    cosine = Fraction(leg_a, hypotenuse)
    sine = Fraction(leg_b, hypotenuse)
    rotation = _identity_fraction(dimension)
    rotation[0][0] = cosine
    rotation[0][1] = -sine
    rotation[1][0] = sine
    rotation[1][1] = cosine

    normal_square = sum(value * value for value in normal)
    reflection = [
        [
            Fraction(1 if row == column else 0)
            - Fraction(2 * normal[row] * normal[column], normal_square)
            for column in range(dimension)
        ]
        for row in range(dimension)
    ]
    composition = _fraction_matrix_multiply(reflection, rotation)
    return rotation, reflection, composition


def _transform_point(
    matrix: list[list[Fraction]],
    point: list[int],
) -> list[Fraction]:
    return [
        sum((matrix[row][column] * point[column] for column in range(len(point))), Fraction(0))
        for row in range(len(point))
    ]


def _fraction_matrix_texts(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _fraction_vector_texts(vector: list[Fraction]) -> list[str]:
    return [fraction_text(value) for value in vector]


def _reflection_isometry_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    if difficulty <= 2:
        dimension = 2
    elif difficulty <= 6:
        dimension = rng.choice((2, 3))
    else:
        dimension = 3
    max_hypotenuse = 5 + 5 * difficulty
    triples = _primitive_triples(max_hypotenuse)
    triple = rng.choice(triples)
    if rng.random() < 0.5:
        triple = (triple[1], triple[0], triple[2])

    normal_bound = 1 + difficulty
    normal = [rng.randint(-normal_bound, normal_bound) for _ in range(dimension)]
    while not any(normal):
        normal = [rng.randint(-normal_bound, normal_bound) for _ in range(dimension)]

    point_count = 2 + difficulty // 3
    point_bound = 2 + difficulty
    points = [
        [rng.randint(-point_bound, point_bound) for _ in range(dimension)]
        for _ in range(point_count)
    ]

    rotation, reflection, composition = _reflection_matrices(
        dimension,
        triple,
        normal,
    )
    determinant_fraction = _fraction_determinant(composition)
    if determinant_fraction.denominator != 1:
        raise ValueError("reflection-rotation determinant must be integral")
    determinant = determinant_fraction.numerator
    orientation_preserving = determinant > 0
    transformed_points = [_transform_point(composition, point) for point in points]
    fixed_basis = _fixed_space_basis(composition)

    rotation_text = _fraction_matrix_texts(rotation)
    reflection_text = _fraction_matrix_texts(reflection)
    composition_text = _fraction_matrix_texts(composition)
    transformed_text = [_fraction_vector_texts(point) for point in transformed_points]
    basis_text = [_fraction_vector_texts(vector) for vector in fixed_basis]

    answer = {
        "rotation_matrix": rotation_text,
        "reflection_matrix": reflection_text,
        "composition_matrix": composition_text,
        "determinant": determinant,
        "orientation_preserving": orientation_preserving,
        "transformed_points": transformed_text,
        "fixed_space_basis": basis_text,
        "fixed_dimension": len(fixed_basis),
    }
    spec = {
        "spec_version": 1,
        "task_type": "reflection_isometry",
        "inputs": {
            "dimension": dimension,
            "triple": [triple[0], triple[1], triple[2]],
            "normal": normal,
            "points": points,
        },
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "rotation_matrix",
                "reflection_matrix",
                "composition_matrix",
                "determinant",
                "orientation_preserving",
                "transformed_points",
                "fixed_space_basis",
                "fixed_dimension",
            ],
        },
    }
    steps = (
        step_text(
            "constituent_matrices",
            rotation_matrix=rotation_text,
            reflection_matrix=reflection_text,
        ),
        step_text(
            "composition_determinant",
            composition_matrix=composition_text,
            determinant=determinant,
            orientation_preserving=orientation_preserving,
        ),
        step_text(
            "fixed_space_and_points",
            transformed_points=transformed_text,
            fixed_space_basis=basis_text,
            fixed_dimension=len(fixed_basis),
        ),
    )
    structure_key = (
        "reflection_isometry:"
        f"dimension={dimension}:triple={json_answer(list(triple))}:"
        f"normal={json_answer(normal)}:points={json_answer(points)}"
    )
    return spec, json_answer(answer), steps, structure_key


def _linear_group_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        f"Let A be the {values['n']} by {values['n']} integer matrix "
        f"{_matrix_text(values['A'])}, regarded over the finite field F_{values['p']}. "
        "Compute |GL(n,p)| using product_(i=0..n-1)(p^n-p^i), and "
        "|SL(n,p)| = |GL(n,p)|/(p-1). Reduce det(A) modulo p, find the modular "
        "inverse when it exists, and determine the multiplicative order of A in "
        f"GL(n,p). {_LINEAR_GROUP_OUTPUT}"
    )


def _linear_group_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        f"A reversible array transform acts on {values['n']}-dimensional vectors "
        f"over F_{values['p']}. Its coefficient rows are "
        f"{_matrix_text(values['A'])}. Audit the transform by computing the full "
        "invertible-matrix group order, the determinant-one subgroup order, the "
        "transform determinant modulo the field size, its modular inverse if the "
        "transform is reversible, and the number of repeated applications needed "
        f"to return to the identity. {_LINEAR_GROUP_OUTPUT}"
    )


def _analytic_inequality_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    polynomial = values["polynomial"]
    power = "2" if polynomial == "square" else "4"
    return (
        f"Take positive values x = {_fraction_list_text(values['x'])} with positive "
        f"integer weights w = {_integer_list_text(values['weights'])}. Let "
        f"u = {_integer_list_text(values['u'])} and "
        f"v = {_integer_list_text(values['v'])} be integer vectors, and let "
        f"f(t) = t^{power}. Using the weighted expectation "
        "E[g] = (sum_i w_i g(x_i))/(sum_i w_i), compute the weighted arithmetic "
        "mean, weighted harmonic mean (sum_i w_i)/(sum_i w_i/x_i), the exact "
        "Cauchy-Schwarz deficit of u and v, and the Jensen comparison for f. "
        f"{_ANALYTIC_INEQUALITY_OUTPUT}"
    )


def _analytic_inequality_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    polynomial = values["polynomial"]
    power = "2" if polynomial == "square" else "4"
    return (
        f"A laboratory records positive measurements "
        f"{_fraction_list_text(values['x'])}, with reliability weights "
        f"{_integer_list_text(values['weights'])}. Two error directions are "
        f"u = {_integer_list_text(values['u'])} and "
        f"v = {_integer_list_text(values['v'])}. For the convex cost "
        f"f(t) = t^{power}, report the weighted average and weighted harmonic "
        "summary, the Cauchy-Schwarz slack of the direction vectors, and the "
        "exact gap between the weighted average cost and the cost at the weighted "
        f"mean. {_ANALYTIC_INEQUALITY_OUTPUT}"
    )


def _reflection_isometry_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    dimension = values["dimension"]
    leg_a, leg_b, hypotenuse = values["triple"]
    normal = values["normal"]
    points = values["points"]
    axis = "origin" if dimension == 2 else "z-axis"
    return (
        f"In exact {dimension}-dimensional Euclidean space, let R be the rotation "
        f"about the {axis} with cos(theta) = {leg_a}/{hypotenuse} and "
        f"sin(theta) = {leg_b}/{hypotenuse}. For the nonzero normal "
        f"n = {_integer_list_text(normal)}, define H = I - 2 n n^T/(n.n), and "
        "put M = H R. Form both constituent matrices and their composition, then "
        f"apply M to the points {_matrix_text(points)}. Determine the determinant "
        "and orientation behavior, and solve M v = v exactly for a basis of the "
        f"fixed space. {_REFLECTION_ISOMETRY_OUTPUT}"
    )


def _reflection_isometry_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    dimension = values["dimension"]
    leg_a, leg_b, hypotenuse = values["triple"]
    normal = values["normal"]
    points = values["points"]
    setting = "A flat optical bench" if dimension == 2 else "A three-dimensional scanner"
    axis = "central pivot" if dimension == 2 else "vertical axis"
    return (
        f"{setting} rotates a sample about its {axis}, using cosine "
        f"{leg_a}/{hypotenuse} and sine {leg_b}/{hypotenuse}, then reflects it "
        "across the line or plane with unit-normal direction "
        f"n = {_integer_list_text(normal)}. The reflection is "
        "H = I - 2 n n^T/(n.n), and the complete motion is M = H R. Track the "
        f"points {_matrix_text(points)} through the complete motion, report the "
        "two stages and their composition, decide whether the motion preserves "
        "orientation, and find all directions left fixed by M. "
        f"{_REFLECTION_ISOMETRY_OUTPUT}"
    )


@register_generator
class LinearGroupGenerator(L3SpecGenerator):
    generator_id = "msc20_linear_group_v1"
    verifier_id = "msc20_linear_group_verifier_v1"
    msc_codes = ("20G40",)
    msc_primary = "20"
    branch_name = "linear_group"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc20_linear_group_family"
    seed_scope = "msc20_linear_group_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _linear_group_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _linear_group_symbolic(spec)


@register_generator
class LinearGroupWordProblemGenerator(LinearGroupGenerator):
    generator_id = "msc20_linear_group_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _linear_group_word(spec)


@register_generator
class AnalyticInequalityGenerator(L3SpecGenerator):
    generator_id = "msc26_analytic_inequality_v1"
    verifier_id = "msc26_analytic_inequality_verifier_v1"
    msc_codes = ("26D15",)
    msc_primary = "26"
    branch_name = "analytic_inequality"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc26_analytic_inequality_family"
    seed_scope = "msc26_analytic_inequality_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _analytic_inequality_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _analytic_inequality_symbolic(spec)


@register_generator
class AnalyticInequalityWordProblemGenerator(AnalyticInequalityGenerator):
    generator_id = "msc26_analytic_inequality_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _analytic_inequality_word(spec)


@register_generator
class ReflectionIsometryGenerator(L3SpecGenerator):
    generator_id = "msc51_reflection_isometry_v1"
    verifier_id = "msc51_reflection_isometry_verifier_v1"
    msc_codes = ("51F15",)
    msc_primary = "51"
    branch_name = "reflection_isometry"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc51_reflection_isometry_family"
    seed_scope = "msc51_reflection_isometry_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _reflection_isometry_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _reflection_isometry_symbolic(spec)


@register_generator
class ReflectionIsometryWordProblemGenerator(ReflectionIsometryGenerator):
    generator_id = "msc51_reflection_isometry_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _reflection_isometry_word(spec)
