from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_X = sp.Symbol("x")
_Y = sp.Symbol("y")
_T = sp.Symbol("t")
_RESULTANT_MODES = ("univariate", "bivariate")
_SPECIAL_MATRIX_MODES = ("circulant", "toeplitz", "tridiagonal")
_TRIPLES = (
    (3, 4, 5),
    (5, 12, 13),
    (8, 15, 17),
    (7, 24, 25),
    (20, 21, 29),
    (9, 40, 41),
    (12, 35, 37),
    (11, 60, 61),
)


def _trim(coefficients: list[int]) -> list[int]:
    result = list(coefficients)
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result or [0]


def _nonzero_value(rng: random.Random, bound: int) -> int:
    return rng.choice((-1, 1)) * rng.randint(1, bound)


def _random_polynomial(
    rng: random.Random,
    degree: int,
    bound: int,
) -> list[int]:
    coefficients = [rng.randint(-bound, bound) for _ in range(degree)]
    coefficients.append(_nonzero_value(rng, bound))
    return _trim(coefficients)


def _random_polynomial_allow_zero(
    rng: random.Random,
    degree: int,
    bound: int,
) -> list[int]:
    return _trim([rng.randint(-bound, bound) for _ in range(degree + 1)])


def _multiply_polynomials(first: list[int], second: list[int]) -> list[int]:
    product = [0] * (len(first) + len(second) - 1)
    for first_power, first_value in enumerate(first):
        for second_power, second_value in enumerate(second):
            product[first_power + second_power] += first_value * second_value
    return _trim(product)


def _proportional_integer_sequences(
    first: list[int],
    second: list[int],
) -> bool:
    if len(first) != len(second):
        return False
    ratio: Fraction | None = None
    for first_value, second_value in zip(first, second, strict=True):
        if first_value == 0:
            if second_value != 0:
                return False
            continue
        if ratio is None:
            ratio = Fraction(second_value, first_value)
        elif second_value != ratio * first_value:
            return False
    return True


def _proportional_integer_matrices(
    first: list[list[int]],
    second: list[list[int]],
) -> bool:
    if len(first) != len(second):
        return False
    first_flat = [value for row in first for value in row]
    second_flat = [value for row in second for value in row]
    return _proportional_integer_sequences(first_flat, second_flat)


def _sylvester_integer_matrix(first: list[int], second: list[int]) -> list[list[int]]:
    """Sylvester matrix in descending coefficient order."""
    first_degree = len(first) - 1
    second_degree = len(second) - 1
    size = first_degree + second_degree
    first_descending = list(reversed(first))
    second_descending = list(reversed(second))
    matrix = [[0] * size for _ in range(size)]
    for row in range(second_degree):
        for offset, coefficient in enumerate(first_descending):
            column = row + offset
            if column < size:
                matrix[row][column] = coefficient
    for row in range(first_degree):
        for offset, coefficient in enumerate(second_descending):
            column = row + offset
            if column < size:
                matrix[second_degree + row][column] = coefficient
    return matrix


def _determinant_bareiss(matrix: list[list[int]]) -> int:
    """Exact fraction-free determinant for a small integer matrix."""
    size = len(matrix)
    if size == 0:
        return 1
    work = [row[:] for row in matrix]
    sign = 1
    previous_pivot = 1
    for column in range(size - 1):
        if work[column][column] == 0:
            pivot_row = next(
                (row for row in range(column + 1, size) if work[row][column] != 0),
                None,
            )
            if pivot_row is None:
                return 0
            work[column], work[pivot_row] = work[pivot_row], work[column]
            sign = -sign
        pivot = work[column][column]
        for row in range(column + 1, size):
            for inner in range(column + 1, size):
                numerator = work[row][inner] * pivot - work[row][column] * work[column][inner]
                work[row][inner] = numerator // previous_pivot
        previous_pivot = pivot
        for row in range(column + 1, size):
            work[row][column] = 0
    return sign * work[-1][-1]


def _as_fraction(value: object) -> Fraction:
    rational = value if isinstance(value, sp.Rational) else sp.Rational(value)
    return Fraction(int(rational.p), int(rational.q))


def _monic_gcd(first: list[int], second: list[int]) -> sp.Poly:
    first_poly = sp.Poly(list(reversed(first)), _X)
    second_poly = sp.Poly(list(reversed(second)), _X)
    return sp.gcd(first_poly, second_poly).monic()


def _ascending_fraction_coefficients(poly: sp.Poly) -> list[Fraction]:
    return [_as_fraction(value) for value in poly.all_coeffs()[::-1]]


def _distinct_common_root_count(gcd_poly: sp.Poly) -> int:
    degree = int(gcd_poly.degree())
    if degree <= 0:
        return 0
    repeated = sp.Poly(sp.gcd(gcd_poly, gcd_poly.diff()), _X)
    return degree - int(repeated.degree())


def _univariate_solution(
    first: list[int],
    second: list[int],
    third: list[int],
) -> tuple[dict[str, object], tuple[str, ...]]:
    sylvester = _sylvester_integer_matrix(first, second)
    resultant = _determinant_bareiss(sylvester)
    gcd_poly = _monic_gcd(first, second)
    gcd_degree = int(gcd_poly.degree())
    gcd_coefficients = [_as_fraction(value) for value in gcd_poly.all_coeffs()[::-1]]
    common_root_count = _distinct_common_root_count(gcd_poly)
    remainder_poly = sp.rem(sp.Poly(list(reversed(third)), _X), gcd_poly)
    remainder = [_as_fraction(value) for value in remainder_poly.all_coeffs()[::-1]]
    h_in_ideal = not any(remainder)
    answer = {
        "resultant": resultant,
        "gcd_degree": gcd_degree,
        "common_root_count": common_root_count,
        "h_remainder_mod_gcd": [fraction_text(value) for value in remainder],
        "h_in_ideal": h_in_ideal,
    }
    steps = (
        step_text("sylvester_matrix", value=sylvester, resultant=resultant),
        step_text(
            "gcd",
            value=[fraction_text(value) for value in gcd_coefficients],
            degree=gcd_degree,
            common_root_count=common_root_count,
        ),
        step_text(
            "membership_remainder",
            value=[fraction_text(value) for value in remainder],
            h_in_ideal=h_in_ideal,
        ),
    )
    return answer, steps


def _build_univariate(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    max_degree = min(5, 1 + (difficulty - 1) // 2)
    min_degree = max(1, max_degree - 1)
    bound = 10 * difficulty
    first_degree = rng.randint(min_degree, max_degree)
    second_degree = rng.randint(min_degree, max_degree)

    first: list[int] | None = None
    second: list[int] | None = None
    if max_degree >= 2 and rng.random() < 0.45:
        common_degree = rng.randint(1, min(2, max_degree - 1))
        common = _random_polynomial(
            rng,
            common_degree,
            max(2, bound // 4),
        )
        for _ in range(30):
            first_candidate = _multiply_polynomials(
                common,
                _random_polynomial(
                    rng,
                    first_degree - common_degree,
                    max(2, bound // 4),
                ),
            )
            second_candidate = _multiply_polynomials(
                common,
                _random_polynomial(
                    rng,
                    second_degree - common_degree,
                    max(2, bound // 4),
                ),
            )
            if (
                len(first_candidate) == first_degree + 1
                and len(second_candidate) == second_degree + 1
                and max(map(abs, first_candidate), default=0) <= bound
                and max(map(abs, second_candidate), default=0) <= bound
                and not _proportional_integer_sequences(
                    first_candidate,
                    second_candidate,
                )
            ):
                first = first_candidate
                second = second_candidate
                break
    if first is None or second is None:
        first = _random_polynomial(rng, first_degree, bound)
        second = _random_polynomial(rng, second_degree, bound)
        for _ in range(100):
            if not _proportional_integer_sequences(first, second):
                break
            first = _random_polynomial(rng, first_degree, bound)
            second = _random_polynomial(rng, second_degree, bound)
        else:
            second[0] = 0 if first[0] != 0 else 1
            if _proportional_integer_sequences(first, second):
                raise ArithmeticError("failed to construct non-proportional pair")

    gcd_degree = int(_monic_gcd(first, second).degree())
    membership_choice = rng.randrange(4)
    if gcd_degree > 0 and membership_choice == 0:
        third = [1]
    elif gcd_degree > 0 and membership_choice == 1:
        third = first[:]
    else:
        third = _random_polynomial_allow_zero(
            rng,
            rng.randint(0, max_degree),
            bound,
        )

    answer, steps = _univariate_solution(first, second, third)
    inputs = {"mode": "univariate", "f": first, "g": second, "h": third}
    spec = {
        "spec_version": 1,
        "task_type": "resultant_membership",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "resultant",
                "gcd_degree",
                "common_root_count",
                "h_remainder_mod_gcd",
                "h_in_ideal",
            ],
        },
    }
    return spec, json_answer(answer), steps, f"resultant_membership:{json_answer(inputs)}"


def _random_bivariate_matrix(
    rng: random.Random,
    x_degree: int,
    y_degree: int,
    bound: int,
) -> list[list[int]]:
    matrix = [
        [rng.randint(-bound, bound) for _ in range(x_degree + 1)] for _ in range(y_degree + 1)
    ]
    # Preserve both the y-degree and the x-degree after specialization to y=0.
    matrix[y_degree][x_degree] = _nonzero_value(rng, bound)
    matrix[0][x_degree] = _nonzero_value(rng, bound)
    return matrix


def _bivariate_polynomial(matrix: list[list[int]]) -> sp.Poly:
    expression = 0
    for y_power, row in enumerate(matrix):
        for x_power, coefficient in enumerate(row):
            if coefficient:
                expression += coefficient * _X**x_power * _Y**y_power
    return sp.Poly(expression, _X, _Y)


def _bivariate_multiply(
    first: list[list[int]],
    second: list[list[int]],
) -> list[list[int]]:
    result = [
        [0 for _ in range(len(first[0]) + len(second[0]) - 1)]
        for _ in range(len(first) + len(second) - 1)
    ]
    for first_y, first_row in enumerate(first):
        for second_y, second_row in enumerate(second):
            for first_x, first_value in enumerate(first_row):
                for second_x, second_value in enumerate(second_row):
                    result[first_y + second_y][first_x + second_x] += first_value * second_value
    return result


def _bivariate_resultant_coefficients(first: list[list[int]], second: list[list[int]]) -> list[int]:
    first_poly = _bivariate_polynomial(first)
    second_poly = _bivariate_polynomial(second)
    resultant = sp.resultant(first_poly, second_poly, _X)
    resultant_poly = sp.Poly(sp.expand(resultant), _Y)
    coefficients = [int(value) for value in resultant_poly.all_coeffs()[::-1]]
    if not any(coefficients):
        return coefficients
    sylvester = _sylvester_polynomial_matrix(first, second)
    for y_value in range(len(coefficients) + 1):
        resultant_value = int(
            sum(coefficient * y_value**power for power, coefficient in enumerate(coefficients))
        )
        if resultant_value == 0:
            continue
        evaluated_matrix = sp.Matrix(
            [
                [sp.expand(entry).subs(_Y, y_value) for entry in sylvester.row(row)]
                for row in range(sylvester.rows)
            ]
        )
        determinant_value = int(evaluated_matrix.det())
        if determinant_value == resultant_value:
            return coefficients
        if determinant_value == -resultant_value:
            return [-coefficient for coefficient in coefficients]
        raise ArithmeticError("resultant differs from Sylvester determinant")
    raise ArithmeticError("could not determine resultant sign")


def _x_degree(matrix: list[list[int]]) -> int:
    return max(column for column in range(len(matrix[0])) if any(row[column] for row in matrix))


def _x_coefficient_expression(matrix: list[list[int]], x_power: int) -> sp.Expr:
    expression = 0
    for y_power, row in enumerate(matrix):
        coefficient = row[x_power]
        if coefficient:
            expression += coefficient * _Y**y_power
    return sp.expand(expression)


def _sylvester_polynomial_matrix(
    first: list[list[int]],
    second: list[list[int]],
) -> sp.Matrix:
    first_degree = _x_degree(first)
    second_degree = _x_degree(second)
    size = first_degree + second_degree
    first_descending = [
        _x_coefficient_expression(first, power) for power in range(first_degree, -1, -1)
    ]
    second_descending = [
        _x_coefficient_expression(second, power) for power in range(second_degree, -1, -1)
    ]
    rows: list[list[sp.Expr]] = [[sp.Integer(0) for _ in range(size)] for _ in range(size)]
    for row in range(second_degree):
        for offset, coefficient in enumerate(first_descending):
            column = row + offset
            if column < size:
                rows[row][column] = coefficient
    for row in range(first_degree):
        for offset, coefficient in enumerate(second_descending):
            column = row + offset
            if column < size:
                rows[second_degree + row][column] = coefficient
    return sp.Matrix(rows)


def _build_bivariate(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    max_degree = min(4, 1 + difficulty // 3)
    min_degree = max(1, max_degree - 1)
    bound = 10 * difficulty
    first_x_degree = rng.randint(min_degree, max_degree)
    first_y_degree = rng.randint(min_degree, max_degree)
    second_x_degree = rng.randint(min_degree, max_degree)
    second_y_degree = rng.randint(min_degree, max_degree)
    first = _random_bivariate_matrix(rng, first_x_degree, first_y_degree, bound)
    second = _random_bivariate_matrix(
        rng,
        second_x_degree,
        second_y_degree,
        bound,
    )
    for _ in range(100):
        if not _proportional_integer_matrices(first, second):
            break
        second = _random_bivariate_matrix(
            rng,
            second_x_degree,
            second_y_degree,
            bound,
        )
    else:
        second[0][0] = 0 if first[0][0] != 0 else 1
        if _proportional_integer_matrices(first, second):
            raise ArithmeticError("failed to construct non-proportional matrices")

    if max_degree >= 2 and rng.randrange(8) == 0:
        cofactor_bound = max(2, bound // 10)
        cofactor_degree = max_degree - 1
        first_cofactor = _random_bivariate_matrix(
            rng,
            cofactor_degree,
            cofactor_degree,
            cofactor_bound,
        )
        second_cofactor = _random_bivariate_matrix(
            rng,
            cofactor_degree,
            cofactor_degree,
            cofactor_bound,
        )
        if not _proportional_integer_matrices(first_cofactor, second_cofactor):
            common = [
                [rng.randint(-cofactor_bound, cofactor_bound), 1],
                [1, 0],
            ]
            common_first = _bivariate_multiply(common, first_cofactor)
            common_second = _bivariate_multiply(common, second_cofactor)
            if (
                max(
                    abs(value)
                    for matrix in (common_first, common_second)
                    for row in matrix
                    for value in row
                )
                <= bound
            ):
                first, second = common_first, common_second

    resultant_y = _bivariate_resultant_coefficients(first, second)
    resultant_at_y0 = resultant_y[0]
    common_root_at_y0 = resultant_at_y0 == 0
    answer = {
        "resultant_y": resultant_y,
        "resultant_at_y0": resultant_at_y0,
        "common_root_at_y0": common_root_at_y0,
    }
    steps = (
        step_text("sylvester_determinant", value=resultant_y),
        step_text(
            "evaluation",
            value=resultant_at_y0,
            common_root_at_y0=common_root_at_y0,
        ),
    )
    inputs = {"mode": "bivariate", "f": first, "g": second}
    spec = {
        "spec_version": 1,
        "task_type": "resultant_membership",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "resultant_y",
                "resultant_at_y0",
                "common_root_at_y0",
            ],
        },
    }
    return spec, json_answer(answer), steps, f"resultant_membership:{json_answer(inputs)}"


@register_generator
class ResultantMembershipGenerator(L3SpecGenerator):
    generator_id = "msc13_resultant_membership_v1"
    verifier_id = "msc13_resultant_membership_verifier_v1"
    msc_codes = ("13P05",)
    msc_primary = "13"
    branch_name = "commutative_algebra_resultants"
    framing_type = "symbolic"
    structure_family = "msc13_resultant_membership_family"
    seed_scope = "msc13_resultant_membership_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = _RESULTANT_MODES[rng.randrange(len(_RESULTANT_MODES))]
        if mode == "univariate":
            return _build_univariate(rng, difficulty)
        return _build_bivariate(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "univariate":
            return (
                "For polynomials f, g, h in Q[x], use the ascending coefficient "
                f"lists f={values['f']}, g={values['g']}, h={values['h']}. Form "
                "the Sylvester matrix with descending coefficients, using one "
                "shifted row of f for each degree of g followed by one shifted "
                "row of g for each degree of f; its determinant is the resultant. "
                "Let d be the monic gcd of f and g in Q[x]. Report gcd_degree="
                "deg(d) and common_root_count as the number of distinct common "
                "roots in the algebraic closure. Divide h by d and report the "
                "remainder coefficients in ascending order (use [0] for zero). "
                "h_in_ideal means h belongs to the ideal (f,g) in Q[x], equivalently "
                "that this remainder is zero. Return a JSON object with keys "
                "resultant (integer), gcd_degree (integer), common_root_count "
                "(integer), h_remainder_mod_gcd (ascending exact rational strings), "
                "and h_in_ideal (boolean)."
            )
        return (
            "For f, g in Q[x,y], the coefficient matrices use rows indexed by "
            "the y-degree and columns by the x-degree, so entry [j][i] multiplies "
            f"x^i*y^j: f={values['f']} and g={values['g']}. Eliminate x with "
            "the polynomial Sylvester matrix over Q[y]. Return resultant_y as "
            "the determinant polynomial's coefficients in ascending y-degree "
            "order. Evaluate that exact resultant polynomial at y=0 for "
            "resultant_at_y0, and define common_root_at_y0 to be true exactly "
            "when resultant_at_y0=0 (this is the requested resultant-polynomial "
            "test, not a separate gcd after specialization). Return a JSON "
            "object with keys resultant_y (ascending integer coefficients), "
            "resultant_at_y0 (integer), and common_root_at_y0 (boolean)."
        )


@register_generator
class ResultantMembershipWordProblemGenerator(ResultantMembershipGenerator):
    generator_id = "msc13_resultant_membership_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "univariate":
            return (
                "A commutative-algebra membership exercise gives f="
                f"{values['f']}, g={values['g']}, and h={values['h']} as "
                "ascending integer coefficient lists in Q[x]. Compute the "
                "resultant from the descending-coefficient Sylvester determinant, "
                "then find the monic polynomial gcd d of f and g. The gcd_degree "
                "is deg(d), while common_root_count counts distinct common roots "
                "in the algebraic closure. Reduce h modulo d and return the "
                "ascending remainder coefficients, with [0] for the zero "
                "polynomial. Membership h_in_ideal means h is in (f,g) over "
                "Q[x], equivalently the remainder is zero. Return JSON with keys "
                "resultant, gcd_degree, common_root_count, h_remainder_mod_gcd, "
                "and h_in_ideal, using exact rational strings for remainder "
                "coefficients and a boolean for membership."
            )
        return (
            "A polynomial-elimination exercise supplies two integer coefficient "
            "matrices in which row j and column i give the coefficient of "
            f"x^i*y^j: f={values['f']} and g={values['g']}. Treat them as "
            "polynomials in x whose coefficients are polynomials in y, and "
            "eliminate x using the Sylvester determinant. Return resultant_y "
            "in ascending y-coefficient order, then evaluate that same exact "
            "resultant polynomial at zero. common_root_at_y0 is defined by the "
            "requested test resultant_y(0)=0, not by recomputing a gcd after "
            "specialization. Return JSON with keys resultant_y, "
            "resultant_at_y0, and common_root_at_y0 (boolean)."
        )


def _circulant_matrix(size: int, a_value: int, b_value: int, c_value: int) -> list[list[int]]:
    if size == 2:
        return [[a_value, b_value], [b_value, a_value]]
    if size == 3:
        return [
            [a_value, b_value, b_value],
            [b_value, a_value, b_value],
            [b_value, b_value, a_value],
        ]
    return [
        [a_value, b_value, c_value, b_value],
        [b_value, a_value, b_value, c_value],
        [c_value, b_value, a_value, b_value],
        [b_value, c_value, b_value, a_value],
    ]


def _block_sizes(rng: random.Random, size: int) -> list[int]:
    sizes: list[int] = []
    remaining = size
    while remaining:
        if remaining == 1:
            sizes.append(1)
            break
        if remaining == 2:
            sizes.append(2)
            break
        if rng.random() < 0.7:
            sizes.append(2)
            remaining -= 2
        else:
            sizes.append(1)
            remaining -= 1
    return sizes


def _tridiagonal_blocks(
    rng: random.Random,
    size: int,
    difficulty: int,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    bound = 40 + 10 * difficulty
    scale_bound = 3 + difficulty // 2
    block_specs: list[dict[str, Any]] = []
    blocks: list[list[int]] = []
    for block_size in _block_sizes(rng, size):
        if block_size == 1:
            value = rng.randint(-bound, bound)
            block_specs.append({"kind": "scalar", "value": value})
            blocks.append([[value]])
            continue
        first_leg, second_leg, hypotenuse = rng.choice(_TRIPLES)
        if rng.getrandbits(1):
            first_leg, second_leg = second_leg, first_leg
        if rng.getrandbits(1):
            first_leg = -first_leg
        if rng.getrandbits(1):
            second_leg = -second_leg
        scale = rng.randint(1, scale_bound)
        center = rng.randint(-bound, bound)
        diagonal_offset = scale * first_leg
        off_diagonal = scale * second_leg
        block_specs.append(
            {
                "kind": "symmetric_2x2",
                "center": center,
                "offset": diagonal_offset,
                "off_diagonal": off_diagonal,
            }
        )
        blocks.append(
            [
                [center + diagonal_offset, off_diagonal],
                [off_diagonal, center - diagonal_offset],
            ]
        )
    matrix = [[0] * size for _ in range(size)]
    offset = 0
    for block in blocks:
        for row, values in enumerate(block):
            for column, value in enumerate(values):
                matrix[offset + row][offset + column] = value
        offset += len(block)
    return block_specs, matrix


def _matrix_details(matrix: list[list[int]]) -> dict[str, object]:
    sympy_matrix = sp.Matrix(matrix)
    size = len(matrix)
    determinant = int(sympy_matrix.det())
    trace = int(sympy_matrix.trace())
    charpoly = [int(value) for value in sympy_matrix.charpoly(_T).all_coeffs()]
    roots = sp.roots(sympy_matrix.charpoly(_T).as_expr(), _T)
    if sum(roots.values()) != size:
        raise ValueError("characteristic polynomial did not split into linear factors")
    eigenvalues: list[tuple[Fraction, int]] = []
    for root, multiplicity in roots.items():
        if not root.is_Rational:
            raise ValueError("special matrix has a nonrational eigenvalue")
        eigenvalues.append((_as_fraction(root), int(multiplicity)))
    eigenvalues.sort(key=lambda item: item[0])
    if determinant:
        inverse_matrix = sympy_matrix.inv()
        inverse: list[list[str]] | None = [
            [fraction_text(_as_fraction(inverse_matrix[row, column])) for column in range(size)]
            for row in range(size)
        ]
    else:
        inverse = None
    return {
        "matrix": matrix,
        "determinant": determinant,
        "trace": trace,
        "charpoly": charpoly,
        "eigenvalues": [
            [fraction_text(value), multiplicity] for value, multiplicity in eigenvalues
        ],
        "inverse": inverse,
    }


def _build_circulant(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], list[list[int]]]:
    size = min(4, 2 + (difficulty - 1) // 3)
    bound = 40 + 10 * difficulty
    a_value = rng.randint(-bound, bound)
    b_value = rng.randint(-bound, bound)
    c_value = rng.randint(-bound, bound) if size == 4 else 0
    if size < 4 and a_value == 0 and b_value == 0:
        a_value = 1
    if size == 4 and a_value == 0 and b_value == 0 and c_value == 0:
        a_value = 1
    inputs: dict[str, Any] = {
        "mode": "circulant",
        "n": size,
        "a": a_value,
        "b": b_value,
    }
    if size == 4:
        inputs["c"] = c_value
    return inputs, _circulant_matrix(size, a_value, b_value, c_value)


def _build_toeplitz(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], list[list[int]]]:
    bound = 40 + 10 * difficulty
    a_value = rng.randint(-bound, bound)
    kernel = rng.randint(-max(1, bound // 4), max(1, bound // 4))
    scale_bound = 3 + difficulty // 2
    first_scale = rng.randint(1, scale_bound)
    second_scale = rng.randint(1, scale_bound)
    b_value = kernel * first_scale * first_scale
    c_value = kernel * second_scale * second_scale
    inputs = {
        "mode": "toeplitz",
        "n": 2,
        "a": a_value,
        "b": b_value,
        "c": c_value,
    }
    return inputs, [[a_value, b_value], [c_value, a_value]]


def _build_tridiagonal(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], list[list[int]]]:
    size = min(6, 2 + (difficulty - 1) // 2)
    block_specs, matrix = _tridiagonal_blocks(rng, size, difficulty)
    inputs = {"mode": "tridiagonal", "n": size, "blocks": block_specs}
    return inputs, matrix


@register_generator
class SpecialMatrixGenerator(L3SpecGenerator):
    generator_id = "msc15_special_matrix_v1"
    verifier_id = "msc15_special_matrix_verifier_v1"
    msc_codes = ("15B05",)
    msc_primary = "15"
    branch_name = "linear_algebra_special_matrices"
    framing_type = "symbolic"
    structure_family = "msc15_special_matrix_family"
    seed_scope = "msc15_special_matrix_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = _SPECIAL_MATRIX_MODES[rng.randrange(len(_SPECIAL_MATRIX_MODES))]
        if mode == "circulant":
            inputs, matrix = _build_circulant(rng, difficulty)
        elif mode == "toeplitz":
            inputs, matrix = _build_toeplitz(rng, difficulty)
        else:
            inputs, matrix = _build_tridiagonal(rng, difficulty)
        details = _matrix_details(matrix)
        answer = {
            "matrix": details["matrix"],
            "determinant": details["determinant"],
            "trace": details["trace"],
            "charpoly": details["charpoly"],
            "eigenvalues": details["eigenvalues"],
            "inverse": details["inverse"],
        }
        steps = (
            step_text("matrix_entries", value=matrix),
            step_text("characteristic_polynomial", value=details["charpoly"]),
            step_text(
                "determinant_trace",
                determinant=details["determinant"],
                trace=details["trace"],
            ),
            step_text(
                "eigenvalues_inverse",
                eigenvalues=details["eigenvalues"],
                inverse=details["inverse"],
            ),
        )
        spec = {
            "spec_version": 1,
            "task_type": "special_matrix",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "matrix",
                    "determinant",
                    "trace",
                    "charpoly",
                    "eigenvalues",
                    "inverse",
                ],
            },
        }
        return (
            spec,
            json_answer(answer),
            steps,
            f"special_matrix:mode={mode}:matrix={json_answer(details['matrix'])}",
        )

    @staticmethod
    def _matrix_from_inputs(inputs: dict[str, Any]) -> list[list[int]]:
        mode = inputs["mode"]
        if mode == "circulant":
            return _circulant_matrix(
                int(inputs["n"]),
                int(inputs["a"]),
                int(inputs["b"]),
                int(inputs.get("c", 0)),
            )
        if mode == "toeplitz":
            return [
                [int(inputs["a"]), int(inputs["b"])],
                [int(inputs["c"]), int(inputs["a"])],
            ]
        size = int(inputs["n"])
        matrix = [[0] * size for _ in range(size)]
        offset = 0
        for block in inputs["blocks"]:
            if block["kind"] == "scalar":
                block_matrix = [[int(block["value"])]]
            else:
                center = int(block["center"])
                diagonal_offset = int(block["offset"])
                off_diagonal = int(block["off_diagonal"])
                block_matrix = [
                    [center + diagonal_offset, off_diagonal],
                    [off_diagonal, center - diagonal_offset],
                ]
            for row, row_values in enumerate(block_matrix):
                for column, value in enumerate(row_values):
                    matrix[offset + row][offset + column] = value
            offset += len(block_matrix)
        return matrix

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        matrix = self._matrix_from_inputs(values)
        return (
            f"For the structured integer matrix A={matrix} (mode "
            f"{values['mode']}), compute det(A), trace(A), the characteristic "
            "polynomial p(t)=det(t*I-A), all eigenvalues, and the inverse when "
            "it exists. charpoly must list the coefficients of p(t) in "
            "descending degree order with leading coefficient 1. eigenvalues "
            "must be [value,multiplicity] pairs sorted by increasing rational "
            "value, with values written as exact rational strings and repeated "
            "roots combined. inverse is a row-major matrix of exact rational "
            "strings, or null when det(A)=0. Return a JSON object with keys "
            "matrix, determinant, trace, charpoly, eigenvalues, and inverse."
        )


@register_generator
class SpecialMatrixWordProblemGenerator(SpecialMatrixGenerator):
    generator_id = "msc15_special_matrix_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        matrix = self._matrix_from_inputs(values)
        return (
            "A structured-matrix computation concerns the integer matrix "
            f"A={matrix}, constructed in {values['mode']} mode. Find its "
            "determinant and trace, its characteristic polynomial p(t)=det(tI-A), "
            "its eigenvalues with multiplicities, and its inverse if A is "
            "nonsingular. Report charpoly in descending degree order, and list "
            "eigenvalues as [exact rational string,multiplicity] pairs sorted "
            "by increasing value with duplicate roots combined. Return inverse "
            "as row-major exact rational strings, or null for a singular "
            "matrix. Return JSON with keys matrix, determinant, trace, "
            "charpoly, eigenvalues, and inverse."
        )
