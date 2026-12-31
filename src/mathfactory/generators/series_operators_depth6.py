from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text, join_signed_terms

_CESARO_FIELDS = [
    "sequence_terms",
    "partial_sums",
    "cesaro_means",
    "cesaro_limit",
    "limit_identity",
]
_FOURIER_FIELDS = [
    "coefficients_f",
    "coefficients_g",
    "inner_product",
    "energy_f",
    "energy_g",
    "parseval_energy",
    "parseval_holds",
]
_OPERATOR_FIELDS = [
    "adjoint_A",
    "commutator",
    "normal",
    "idempotent_defect",
    "symmetry_defect",
    "is_orthogonal_projection",
    "projected_vectors",
]

_CESARO_OUTPUT = (
    "Return a JSON object with exactly the keys sequence_terms, partial_sums, "
    "cesaro_means, cesaro_limit, and limit_identity. sequence_terms lists the first "
    "N terms a_0 through a_{N-1}; partial_sums lists s_n = a_0 + ... + a_n for "
    "n = 0,...,N; cesaro_means lists sigma_n = (s_0 + ... + s_n)/(n+1) for "
    "n = 0,...,N; cesaro_limit is the exact mean of one period; and limit_identity "
    "is the string 'lim sigma_n = ' followed by that exact limit. Write every "
    "rational value as a canonical integer or p/q string."
)

_FOURIER_BASIS = (
    "For an integer k define phi_k(t) = 1 when k = 0, sqrt(2)*cos(k*t) when "
    "k > 0, and sqrt(2)*sin(-k*t) when k < 0. The products phi_m(x)*phi_n(y) "
    "are orthonormal for the normalized inner product <u,v> equal to "
    "(1/(2*pi)^2) times the integral over [-pi,pi]^2 of u*v. "
)
_FOURIER_OUTPUT = (
    "Return a JSON object with exactly the keys coefficients_f, coefficients_g, "
    "inner_product, energy_f, energy_g, parseval_energy, and parseval_holds. "
    "Combine repeated index pairs by adding their coefficients, drop zero "
    "coefficients, and sort the remaining [coefficient, [m,n]] pairs by [m,n] "
    "lexicographically. inner_product is the normalized integral of f*g, "
    "energy_f and energy_g are the two self-inner-products, parseval_energy "
    "repeats energy_f, and parseval_holds records whether the Parseval check "
    "agrees. Write coefficients and energies as canonical rational strings."
)

_OPERATOR_OUTPUT = (
    "Return a JSON object with exactly the keys adjoint_A, commutator, normal, "
    "idempotent_defect, symmetry_defect, is_orthogonal_projection, and "
    "projected_vectors. adjoint_A is A^T, commutator is A*A^T - A^T*A, and "
    "normal says whether the commutator vanishes. idempotent_defect is P^2 - P, "
    "symmetry_defect is P - P^T, and is_orthogonal_projection says whether both "
    "defects vanish. projected_vectors contains P*v for each test vector v in "
    "the stated order. Encode every matrix and vector entry as a canonical "
    "rational string, and every matrix as a list of rows."
)


def _fraction_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _matrix_input(matrix: list[list[Fraction]]) -> list[list[int | str]]:
    return [[_fraction_input(value) for value in row] for row in matrix]


def _random_fraction(
    rng: random.Random,
    numerator_bound: int,
    denominator_bound: int,
) -> Fraction:
    return Fraction(
        rng.randint(-numerator_bound, numerator_bound),
        rng.randint(1, denominator_bound),
    )


def _nonzero_fraction(
    rng: random.Random,
    numerator_bound: int,
    denominator_bound: int,
) -> Fraction:
    numerator = rng.randint(-numerator_bound, numerator_bound)
    if numerator == 0:
        numerator = 1
    return Fraction(numerator, rng.randint(1, denominator_bound))


# ---------------------------------------------------------------------------
# 40C05: Cesaro summability of periodic sequences
# ---------------------------------------------------------------------------


def _cesaro_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    period_length = 2 + (difficulty - 1) // 2
    n_terms = 2 + difficulty
    numerator_bound = 2 + difficulty
    denominator_bound = 1 + difficulty // 4

    alternating = rng.random() < 0.5
    period: list[Fraction] = []
    if alternating:
        sign = rng.choice((-1, 1))
        for _ in range(period_length):
            period.append(sign * _nonzero_fraction(rng, numerator_bound, denominator_bound))
            sign = -sign
    else:
        style = rng.randrange(3)
        if style == 0:
            period = [
                _nonzero_fraction(rng, numerator_bound, denominator_bound)
                for _ in range(period_length)
            ]
        elif style == 1:
            period = [
                -_nonzero_fraction(rng, numerator_bound, denominator_bound)
                for _ in range(period_length)
            ]
        else:
            period = [
                _nonzero_fraction(rng, numerator_bound, denominator_bound)
                for _ in range(period_length)
            ]
            signs = [value > 0 for value in period]
            if all(signs[index] != signs[index + 1] for index in range(period_length - 1)):
                period[-1] = -period[-1]

    period_inputs = [_fraction_input(value) for value in period]
    sequence_terms = [period[index % period_length] for index in range(n_terms)]

    partial_sums: list[Fraction] = []
    running = Fraction(0)
    for index in range(n_terms + 1):
        running += period[index % period_length]
        partial_sums.append(running)

    cesaro_means: list[Fraction] = []
    cumulative = Fraction(0)
    for index, partial in enumerate(partial_sums):
        cumulative += partial
        cesaro_means.append(cumulative / (index + 1))

    cesaro_limit = sum(period, Fraction(0)) / period_length
    limit_text = fraction_text(cesaro_limit)
    limit_identity = f"lim sigma_n = {limit_text}"
    answer = {
        "sequence_terms": [fraction_text(value) for value in sequence_terms],
        "partial_sums": [fraction_text(value) for value in partial_sums],
        "cesaro_means": [fraction_text(value) for value in cesaro_means],
        "cesaro_limit": limit_text,
        "limit_identity": limit_identity,
    }
    inputs = {"period_values": period_inputs, "n_terms": n_terms}
    spec = {
        "spec_version": 1,
        "task_type": "cesaro_summability",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_CESARO_FIELDS)},
    }
    steps = (
        step_text("partial_sums", partial_sums=answer["partial_sums"]),
        step_text("cesaro_averages", cesaro_means=answer["cesaro_means"]),
        step_text(
            "periodic_limit",
            cesaro_limit=limit_text,
            limit_identity=limit_identity,
        ),
    )
    structure_key = f"cesaro_summability:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _period_text(period: list[int | str]) -> str:
    return "(" + ", ".join(str(value) for value in period) + ")"


def _cesaro_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    period = values["period_values"]
    n_terms = values["n_terms"]
    return (
        "Consider the periodic sequence whose first period is "
        f"{_period_text(period)}, repeated by the rule a_(k+L) = a_k with "
        f"L = {len(period)}. Define s_n = a_0 + ... + a_n and "
        "sigma_n = (s_0 + ... + s_n)/(n+1). "
        f"With N = {n_terms}, compute the requested finite data and the exact "
        f"Cesaro limit. {_CESARO_OUTPUT}"
    )


def _cesaro_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    period = values["period_values"]
    n_terms = values["n_terms"]
    return (
        "A repeating signal has one cycle of samples "
        f"{_period_text(period)}. The same cycle repeats indefinitely. Its "
        "running totals are s_n = a_0 + ... + a_n, and its averaged totals are "
        "sigma_n = (s_0 + ... + s_n)/(n+1). "
        f"Take N = {n_terms} and determine the requested finite record together "
        f"with the long-run Cesaro average. {_CESARO_OUTPUT}"
    )


# ---------------------------------------------------------------------------
# 42B05: two-dimensional real trigonometric Fourier series
# ---------------------------------------------------------------------------

Mode = tuple[int, int]
Term = tuple[Fraction, Mode]


def _canonical_terms(terms: list[Term]) -> list[tuple[Mode, Fraction]]:
    combined: dict[Mode, Fraction] = {}
    for coefficient, mode in terms:
        combined[mode] = combined.get(mode, Fraction(0)) + coefficient
    return [(mode, combined[mode]) for mode in sorted(combined) if combined[mode]]


def _terms_json(terms: list[tuple[Mode, Fraction]]) -> list[list[object]]:
    return [[fraction_text(coefficient), [mode[0], mode[1]]] for mode, coefficient in terms]


def _make_fourier_terms(
    rng: random.Random,
    term_count: int,
    mode_bound: int,
    numerator_bound: int,
    denominator_bound: int,
) -> list[Term]:
    terms: list[Term] = []
    used_modes: list[Mode] = []
    for _ in range(term_count):
        if used_modes and rng.random() < 0.35:
            mode = rng.choice(used_modes)
        else:
            mode = (
                rng.randint(-mode_bound, mode_bound),
                rng.randint(-mode_bound, mode_bound),
            )
        coefficient = _nonzero_fraction(rng, numerator_bound, denominator_bound)
        terms.append((coefficient, mode))
        used_modes.append(mode)
    if not _canonical_terms(terms):
        terms[-1] = (Fraction(1), (mode_bound + 1, mode_bound + 1))
    return terms


def _fourier_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    mode_bound = 1 + difficulty // 4
    term_count = 2 + difficulty // 2
    numerator_bound = 1 + difficulty
    denominator_bound = 1 + difficulty // 3

    terms_f = _make_fourier_terms(
        rng,
        term_count,
        mode_bound,
        numerator_bound,
        denominator_bound,
    )
    terms_g = _make_fourier_terms(
        rng,
        term_count,
        mode_bound,
        numerator_bound,
        denominator_bound,
    )
    if rng.random() < 0.65:
        shared_mode = rng.choice([mode for _, mode in terms_f])
        terms_g[-1] = (terms_g[-1][0], shared_mode)
        if not _canonical_terms(terms_g):
            terms_g[-1] = (Fraction(1), (mode_bound + 1, mode_bound + 1))
    canonical_f = _canonical_terms(terms_f)
    canonical_g = _canonical_terms(terms_g)
    coefficients_f = _terms_json(canonical_f)
    coefficients_g = _terms_json(canonical_g)

    f_map = dict((mode, coefficient) for mode, coefficient in canonical_f)
    g_map = dict((mode, coefficient) for mode, coefficient in canonical_g)
    shared_modes = sorted(set(f_map) & set(g_map))
    inner_product = sum(
        (f_map[mode] * g_map[mode] for mode in shared_modes),
        Fraction(0),
    )
    energy_f = sum((coefficient * coefficient for _, coefficient in canonical_f), Fraction(0))
    energy_g = sum((coefficient * coefficient for _, coefficient in canonical_g), Fraction(0))
    answer = {
        "coefficients_f": coefficients_f,
        "coefficients_g": coefficients_g,
        "inner_product": fraction_text(inner_product),
        "energy_f": fraction_text(energy_f),
        "energy_g": fraction_text(energy_g),
        "parseval_energy": fraction_text(energy_f),
        "parseval_holds": True,
    }
    inputs = {
        "terms_f": [
            [_fraction_input(coefficient), [mode[0], mode[1]]] for coefficient, mode in terms_f
        ],
        "terms_g": [
            [_fraction_input(coefficient), [mode[0], mode[1]]] for coefficient, mode in terms_g
        ],
    }
    spec = {
        "spec_version": 1,
        "task_type": "fourier_series_2d",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_FOURIER_FIELDS)},
    }
    steps = (
        step_text(
            "canonical_modes",
            coefficients_f=coefficients_f,
            coefficients_g=coefficients_g,
        ),
        step_text(
            "normalized_inner_product",
            inner_product=fraction_text(inner_product),
        ),
        step_text(
            "parseval_energy",
            energy_f=fraction_text(energy_f),
            energy_g=fraction_text(energy_g),
            parseval_energy=fraction_text(energy_f),
            parseval_holds=True,
        ),
    )
    structure_key = f"fourier_series_2d:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _fourier_expression(terms: list[list[int | str]]) -> str:
    rendered: list[str] = []
    for coefficient, mode in terms:
        factor = f"phi_{mode[0]}(x)*phi_{mode[1]}(y)"
        value = Fraction(coefficient)
        if value == 1:
            rendered.append(factor)
        elif value == -1:
            rendered.append(f"-{factor}")
        else:
            rendered.append(f"{fraction_text(value)}*{factor}")
    return join_signed_terms(rendered)


def _fourier_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        f"{_FOURIER_BASIS}Let f(x,y) = {_fourier_expression(values['terms_f'])} "
        f"and g(x,y) = {_fourier_expression(values['terms_g'])}. Compute the "
        f"canonical mode data and the exact inner-product quantities. {_FOURIER_OUTPUT}"
    )


def _fourier_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        "Two real scalar fields on the square [-pi,pi]^2 are expanded in the "
        f"orthonormal trigonometric basis described here. {_FOURIER_BASIS}"
        f"The first field is f(x,y) = {_fourier_expression(values['terms_f'])}, "
        f"and the second is g(x,y) = {_fourier_expression(values['terms_g'])}. "
        "Determine their canonical expansions and the exact normalized "
        f"inner-product data. {_FOURIER_OUTPUT}"
    )


# ---------------------------------------------------------------------------
# 47B15: special linear operators (adjoints, normality, projections)
# ---------------------------------------------------------------------------

Matrix = list[list[Fraction]]


def _zeros(size: int) -> Matrix:
    return [[Fraction(0) for _ in range(size)] for _ in range(size)]


def _identity(size: int) -> Matrix:
    return [[Fraction(1 if row == column else 0) for column in range(size)] for row in range(size)]


def _transpose(matrix: Matrix) -> Matrix:
    size = len(matrix)
    return [[matrix[column][row] for column in range(size)] for row in range(size)]


def _matmul(left: Matrix, right: Matrix) -> Matrix:
    size = len(left)
    return [
        [
            sum((left[row][k] * right[k][column] for k in range(size)), Fraction(0))
            for column in range(size)
        ]
        for row in range(size)
    ]


def _matrix_add(left: Matrix, right: Matrix, scale: Fraction = Fraction(1)) -> Matrix:
    size = len(left)
    return [
        [left[row][column] + scale * right[row][column] for column in range(size)]
        for row in range(size)
    ]


def _is_zero(matrix: Matrix) -> bool:
    return all(value == 0 for row in matrix for value in row)


def _random_matrix(
    rng: random.Random,
    size: int,
    numerator_bound: int,
    denominator_bound: int,
) -> Matrix:
    return [
        [_random_fraction(rng, numerator_bound, denominator_bound) for _ in range(size)]
        for _ in range(size)
    ]


def _random_symmetric_matrix(
    rng: random.Random,
    size: int,
    numerator_bound: int,
    denominator_bound: int,
) -> Matrix:
    matrix = _zeros(size)
    for row in range(size):
        for column in range(row, size):
            value = _random_fraction(rng, numerator_bound, denominator_bound)
            matrix[row][column] = value
            matrix[column][row] = value
    return matrix


def _normal_matrix(
    rng: random.Random,
    size: int,
    numerator_bound: int,
    denominator_bound: int,
) -> Matrix:
    style = rng.randrange(3)
    if style == 0:
        return _random_symmetric_matrix(
            rng,
            size,
            numerator_bound,
            denominator_bound,
        )
    if style == 1:
        matrix = _zeros(size)
        for index in range(size):
            matrix[index][index] = _random_fraction(
                rng,
                numerator_bound,
                denominator_bound,
            )
        return matrix
    a_value = _random_fraction(rng, numerator_bound, denominator_bound)
    b_value = _random_fraction(rng, numerator_bound, denominator_bound)
    matrix = _zeros(size)
    if size == 2:
        matrix[0][0] = a_value
        matrix[0][1] = b_value
        matrix[1][0] = -b_value
        matrix[1][1] = a_value
        return matrix
    axis = rng.randrange(size)
    others = [index for index in range(size) if index != axis]
    first, second = others
    matrix[first][first] = a_value
    matrix[first][second] = b_value
    matrix[second][first] = -b_value
    matrix[second][second] = a_value
    matrix[axis][axis] = _random_fraction(rng, numerator_bound, denominator_bound)
    return matrix


def _commutator(matrix: Matrix) -> Matrix:
    transpose = _transpose(matrix)
    return _matrix_add(_matmul(matrix, transpose), _matmul(transpose, matrix), Fraction(-1))


def _nonnormal_matrix(
    rng: random.Random,
    size: int,
    numerator_bound: int,
    denominator_bound: int,
) -> Matrix:
    for _ in range(32):
        matrix = _random_matrix(rng, size, numerator_bound, denominator_bound)
        if not _is_zero(_commutator(matrix)):
            return matrix
    matrix = _random_matrix(rng, size, numerator_bound, denominator_bound)
    matrix[0][1] += 1
    if _is_zero(_commutator(matrix)):
        matrix[1][0] += 1
    return matrix


def _projection_matrix(
    rng: random.Random,
    size: int,
    numerator_bound: int,
) -> Matrix:
    style = rng.randrange(3)
    if style == 0:
        vector = [Fraction(rng.randint(-numerator_bound, numerator_bound)) for _ in range(size)]
        if all(value == 0 for value in vector):
            vector[rng.randrange(size)] = Fraction(1)
        norm = sum((value * value for value in vector), Fraction(0))
        outer = [[vector[row] * vector[column] for column in range(size)] for row in range(size)]
        return [[value / norm for value in row] for row in outer]
    if style == 1:
        vector = [Fraction(rng.randint(-numerator_bound, numerator_bound)) for _ in range(size)]
        if all(value == 0 for value in vector):
            vector[rng.randrange(size)] = Fraction(1)
        norm = sum((value * value for value in vector), Fraction(0))
        rank_one = [
            [vector[row] * vector[column] / norm for column in range(size)] for row in range(size)
        ]
        return _matrix_add(_identity(size), rank_one, Fraction(-1))
    indices = list(range(size))
    rng.shuffle(indices)
    rank = rng.randint(1, size - 1)
    selected = set(indices[:rank])
    return [
        [Fraction(1 if row == column and row in selected else 0) for column in range(size)]
        for row in range(size)
    ]


def _nonprojection_matrix(
    rng: random.Random,
    size: int,
    numerator_bound: int,
    denominator_bound: int,
) -> Matrix:
    style = rng.randrange(3)
    for _ in range(32):
        if style == 0:
            matrix = _zeros(size)
            matrix[0][0] = Fraction(1)
            for column in range(1, size):
                matrix[0][column] = _nonzero_fraction(
                    rng,
                    numerator_bound,
                    denominator_bound,
                )
        elif style == 1:
            matrix = _random_symmetric_matrix(
                rng,
                size,
                numerator_bound,
                denominator_bound,
            )
        else:
            matrix = _random_matrix(rng, size, numerator_bound, denominator_bound)
        idempotent = _is_zero(_matrix_add(_matmul(matrix, matrix), matrix, Fraction(-1)))
        symmetric = _is_zero(_matrix_add(matrix, _transpose(matrix), Fraction(-1)))
        if not (idempotent and symmetric):
            return matrix
    matrix = _random_matrix(rng, size, numerator_bound, denominator_bound)
    matrix[0][0] += 1
    return matrix


def _operator_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    size = 2 if difficulty <= 5 else 3
    numerator_bound = 1 + difficulty
    denominator_bound = 1 + difficulty // 4
    vector_count = 1 + difficulty // 3

    if rng.random() < 0.5:
        a_matrix = _normal_matrix(rng, size, numerator_bound, denominator_bound)
    else:
        a_matrix = _nonnormal_matrix(rng, size, numerator_bound, denominator_bound)
    if rng.random() < 0.5:
        p_matrix = _projection_matrix(rng, size, numerator_bound)
    else:
        p_matrix = _nonprojection_matrix(rng, size, numerator_bound, denominator_bound)

    test_vectors = [
        [_random_fraction(rng, numerator_bound, denominator_bound) for _ in range(size)]
        for _ in range(vector_count)
    ]

    adjoint = _transpose(a_matrix)
    commutator = _commutator(a_matrix)
    normal = _is_zero(commutator)
    p_squared = _matmul(p_matrix, p_matrix)
    idempotent_defect = _matrix_add(p_squared, p_matrix, Fraction(-1))
    symmetry_defect = _matrix_add(p_matrix, _transpose(p_matrix), Fraction(-1))
    is_orthogonal_projection = _is_zero(idempotent_defect) and _is_zero(symmetry_defect)
    projected_vectors = [
        [
            sum((p_matrix[row][k] * vector[k] for k in range(size)), Fraction(0))
            for row in range(size)
        ]
        for vector in test_vectors
    ]

    def matrix_text(matrix: Matrix) -> list[list[str]]:
        return [[fraction_text(value) for value in row] for row in matrix]

    answer = {
        "adjoint_A": matrix_text(adjoint),
        "commutator": matrix_text(commutator),
        "normal": normal,
        "idempotent_defect": matrix_text(idempotent_defect),
        "symmetry_defect": matrix_text(symmetry_defect),
        "is_orthogonal_projection": is_orthogonal_projection,
        "projected_vectors": [
            [fraction_text(value) for value in vector] for vector in projected_vectors
        ],
    }
    inputs = {
        "A": _matrix_input(a_matrix),
        "P": _matrix_input(p_matrix),
        "test_vectors": [[_fraction_input(value) for value in vector] for vector in test_vectors],
    }
    spec = {
        "spec_version": 1,
        "task_type": "special_linear_operator",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_OPERATOR_FIELDS)},
    }
    steps = (
        step_text(
            "adjoint_commutator_normal",
            adjoint_A=answer["adjoint_A"],
            commutator=answer["commutator"],
            normal=normal,
        ),
        step_text(
            "projection_defects",
            idempotent_defect=answer["idempotent_defect"],
            symmetry_defect=answer["symmetry_defect"],
            is_orthogonal_projection=is_orthogonal_projection,
        ),
        step_text("projected_vectors", projected_vectors=answer["projected_vectors"]),
    )
    structure_key = f"special_linear_operator:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _matrix_prompt(matrix: list[list[int | str]]) -> str:
    return (
        "[" + ", ".join("[" + ", ".join(str(value) for value in row) + "]" for row in matrix) + "]"
    )


def _vector_prompt(vector: list[int | str]) -> str:
    return "[" + ", ".join(str(value) for value in vector) + "]"


def _operator_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    vectors = ", ".join(
        f"v_{index} = {_vector_prompt(vector)}"
        for index, vector in enumerate(values["test_vectors"])
    )
    size = len(values["A"])
    return (
        f"Let A = {_matrix_prompt(values['A'])} and P = {_matrix_prompt(values['P'])} "
        f"be rational {size} by {size} matrices. The test vectors are {vectors}. "
        f"Compute the adjoint and normality data and the projection data. {_OPERATOR_OUTPUT}"
    )


def _operator_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    vectors = ", ".join(
        f"v_{index} = {_vector_prompt(vector)}"
        for index, vector in enumerate(values["test_vectors"])
    )
    size = len(values["A"])
    return (
        f"A linear filter on R^{size} has matrix A = {_matrix_prompt(values['A'])}, "
        f"while a second operator has matrix P = {_matrix_prompt(values['P'])}. "
        f"The input vectors are {vectors}. Determine the adjoint, commutator, and "
        "normality of the filter, then measure how far the second operator is "
        f"from an orthogonal projection and apply it to each input. {_OPERATOR_OUTPUT}"
    )


@register_generator
class CesaroSummabilityGenerator(L3SpecGenerator):
    generator_id = "msc40_cesaro_mean_v1"
    verifier_id = "msc40_cesaro_mean_verifier_v1"
    msc_codes = ("40C05",)
    msc_primary = "40"
    branch_name = "cesaro_summability"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc40_cesaro_mean_family"
    seed_scope = "msc40_cesaro_mean_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _cesaro_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _cesaro_symbolic(spec)


@register_generator
class CesaroSummabilityWordProblemGenerator(CesaroSummabilityGenerator):
    generator_id = "msc40_cesaro_mean_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _cesaro_word(spec)


@register_generator
class FourierSeries2DGenerator(L3SpecGenerator):
    generator_id = "msc42_fourier_series_2d_v1"
    verifier_id = "msc42_fourier_series_2d_verifier_v1"
    msc_codes = ("42B05",)
    msc_primary = "42"
    branch_name = "fourier_series_2d"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc42_fourier_series_2d_family"
    seed_scope = "msc42_fourier_series_2d_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _fourier_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _fourier_symbolic(spec)


@register_generator
class FourierSeries2DWordProblemGenerator(FourierSeries2DGenerator):
    generator_id = "msc42_fourier_series_2d_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _fourier_word(spec)


@register_generator
class LinearOperatorGenerator(L3SpecGenerator):
    generator_id = "msc47_linear_operator_v1"
    verifier_id = "msc47_linear_operator_verifier_v1"
    msc_codes = ("47B15",)
    msc_primary = "47"
    branch_name = "special_linear_operator"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc47_linear_operator_family"
    seed_scope = "msc47_linear_operator_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _operator_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _operator_symbolic(spec)


@register_generator
class LinearOperatorWordProblemGenerator(LinearOperatorGenerator):
    generator_id = "msc47_linear_operator_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _operator_word(spec)


# Convenient aliases matching the family names used in batch-level reports.
CesaroMeanGenerator = CesaroSummabilityGenerator
CesaroMeanWordProblemGenerator = CesaroSummabilityWordProblemGenerator
CesaroSummabilityWordGenerator = CesaroSummabilityWordProblemGenerator
FourierSeries2dGenerator = FourierSeries2DGenerator
FourierSeries2dWordProblemGenerator = FourierSeries2DWordProblemGenerator
FourierSeries2DWordGenerator = FourierSeries2DWordProblemGenerator
FourierSeries2dWordGenerator = FourierSeries2DWordProblemGenerator
LinearOperatorWordGenerator = LinearOperatorWordProblemGenerator

__all__ = [
    "CesaroMeanGenerator",
    "CesaroMeanWordProblemGenerator",
    "CesaroSummabilityGenerator",
    "CesaroSummabilityWordGenerator",
    "CesaroSummabilityWordProblemGenerator",
    "FourierSeries2DGenerator",
    "FourierSeries2DWordGenerator",
    "FourierSeries2DWordProblemGenerator",
    "FourierSeries2dGenerator",
    "FourierSeries2dWordGenerator",
    "FourierSeries2dWordProblemGenerator",
    "LinearOperatorGenerator",
    "LinearOperatorWordGenerator",
    "LinearOperatorWordProblemGenerator",
]
