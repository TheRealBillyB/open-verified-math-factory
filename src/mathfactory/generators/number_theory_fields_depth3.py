from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import combinations
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

Point = tuple[int, int] | None

_FIELD_D_VALUES = (2, 3, 5, 6, 7, 10, 11, 13, 14, 15)
_ELLIPTIC_PRIMES = tuple(
    value
    for value in range(3, 151)
    if all(value % divisor for divisor in range(2, math.isqrt(value) + 1))
)


def _integer_text(value: int) -> str:
    return fraction_text(Fraction(value))


def _matrix_to_strings(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _minor_determinant(matrix: sp.Matrix, rows: tuple[int, ...], columns: tuple[int, ...]) -> int:
    return int(matrix.extract(rows, columns).det())


def _smith_details(matrix: list[list[int]]) -> dict[str, Any]:
    row_count = len(matrix)
    column_count = len(matrix[0])
    exact_matrix = sp.Matrix(matrix)
    rank = int(exact_matrix.rank())

    determinantal_divisors: list[int] = []
    for order in range(1, rank + 1):
        divisor = 0
        for rows in combinations(range(row_count), order):
            for columns in combinations(range(column_count), order):
                determinant = _minor_determinant(exact_matrix, rows, columns)
                divisor = math.gcd(divisor, abs(determinant))
        if divisor == 0:
            raise ValueError("rank and determinantal divisors are inconsistent")
        determinantal_divisors.append(divisor)

    invariant_factors: list[int] = []
    previous = 1
    for divisor in determinantal_divisors:
        invariant_factors.append(divisor // previous)
        previous = divisor

    smith_diagonal = [[0 for _ in range(column_count)] for _ in range(row_count)]
    for index, invariant in enumerate(invariant_factors):
        smith_diagonal[index][index] = invariant

    determinant = int(exact_matrix.det()) if row_count == column_count else None
    is_unimodular = determinant is not None and abs(determinant) == 1
    diagonal_product = math.prod(invariant_factors)
    return {
        "determinantal_divisors": determinantal_divisors,
        "invariant_factors": invariant_factors,
        "rank": rank,
        "smith_diagonal": smith_diagonal,
        "determinant": determinant,
        "is_unimodular": is_unimodular,
        "diagonal_product": diagonal_product,
    }


@register_generator
class SmithNormalFormGenerator(L3SpecGenerator):
    generator_id = "msc11_smith_normal_form_v1"
    verifier_id = "msc11_smith_normal_form_verifier_v1"
    msc_codes = ("11C20",)
    msc_primary = "11"
    branch_name = "number_theory_smith_normal_form"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_smith_normal_form_family"
    seed_scope = "msc11_smith_normal_form_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        row_count = rng.randint(2, 5)
        column_count = rng.randint(2, 5)
        entry_bound = min(30, 3 + 2 * difficulty)
        while True:
            matrix = [
                [rng.randint(-entry_bound, entry_bound) for _ in range(column_count)]
                for _ in range(row_count)
            ]
            if any(any(row) for row in matrix):
                break
        details = _smith_details(matrix)
        answer = {
            "determinantal_divisors": details["determinantal_divisors"],
            "invariant_factors": details["invariant_factors"],
            "rank": details["rank"],
            "smith_diagonal": details["smith_diagonal"],
            "determinant": details["determinant"],
            "is_unimodular": details["is_unimodular"],
            "diagonal_product": details["diagonal_product"],
        }
        spec = {
            "spec_version": 1,
            "task_type": "smith_normal_form",
            "inputs": {
                "m": row_count,
                "n": column_count,
                "matrix": matrix,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "determinantal_divisors",
                    "invariant_factors",
                    "rank",
                    "smith_diagonal",
                    "determinant",
                    "is_unimodular",
                    "diagonal_product",
                ],
            },
        }
        steps = (
            step_text(
                "determinantal_divisors",
                value=details["determinantal_divisors"],
                rank=details["rank"],
            ),
            step_text(
                "invariant_factors",
                value=details["invariant_factors"],
                smith_diagonal=details["smith_diagonal"],
            ),
            step_text(
                "determinant_check",
                determinant=details["determinant"],
                is_unimodular=details["is_unimodular"],
                diagonal_product=details["diagonal_product"],
            ),
        )
        structure_key = (
            f"smith_normal_form:m={row_count}:n={column_count}:matrix={json_answer(matrix)}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        matrix = values["matrix"]
        intro = "An integer matrix requires a Smith-normal-form audit. " if word else ""
        return (
            f"{intro}Let A = {matrix}, an integer matrix with m = {values['m']} rows "
            f"and n = {values['n']} columns. For each i >= 1, define the "
            "determinantal divisor d_i as the positive greatest common divisor of "
            "the determinants of all i by i minors of A, with d_0 = 1. Let r be "
            "the rank of A. The invariant factors are s_i = d_i/d_(i-1) for "
            "1 <= i <= r. The rectangular Smith shape has m rows and n columns, "
            "is zero off the main diagonal, and has s_1,...,s_r in the first r "
            "main-diagonal positions. Set diagonal_product = product_(i=1)^r s_i "
            "(the empty product is 1). determinant is det(A) for a square matrix "
            "and null otherwise; is_unimodular means that A is square and "
            "|det(A)| = 1. Return a JSON object with keys "
            "determinantal_divisors ([d_1,...,d_r]), invariant_factors "
            "([s_1,...,s_r]), rank, smith_diagonal (the full m by n matrix), "
            "determinant, is_unimodular (boolean), and diagonal_product."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class SmithNormalFormWordProblemGenerator(SmithNormalFormGenerator):
    generator_id = "msc11_smith_normal_form_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)


def _point_json(point: Point) -> list[int] | None:
    return None if point is None else [point[0], point[1]]


def _points_json(points: list[Point]) -> list[list[int] | None]:
    return [_point_json(point) for point in points]


def _enumerate_points(p: int, a: int, b: int) -> list[Point]:
    roots: dict[int, list[int]] = {}
    for y_value in range(p):
        roots.setdefault(y_value * y_value % p, []).append(y_value)
    points: list[Point] = []
    for x_value in range(p):
        right_side = (x_value * x_value * x_value + a * x_value + b) % p
        for y_value in roots.get(right_side, []):
            points.append((x_value, y_value))
    points.sort(key=lambda point: (-1, -1) if point is None else point)
    points.append(None)
    return points


def _point_inverse(point: Point, p: int) -> Point:
    if point is None:
        return None
    return point[0], (-point[1]) % p


def _add_points(left: Point, right: Point, p: int, a: int) -> Point:
    if left is None:
        return right
    if right is None:
        return left
    x_left, y_left = left
    x_right, y_right = right
    if x_left == x_right:
        if (y_left + y_right) % p == 0:
            return None
        if left != right:
            raise ValueError("same-x curve points are not inverses")
        slope = (3 * x_left * x_left + a) * pow(2 * y_left, -1, p) % p
    else:
        slope = (y_right - y_left) * pow(x_right - x_left, -1, p) % p
    x_result = (slope * slope - x_left - x_right) % p
    y_result = (slope * (x_left - x_result) - y_left) % p
    return x_result, y_result


def _scalar_multiple(point: Point, scalar: int, p: int, a: int) -> Point:
    result: Point = None
    addend = point
    remaining = scalar
    while remaining:
        if remaining & 1:
            result = _add_points(result, addend, p, a)
        addend = _add_points(addend, addend, p, a)
        remaining >>= 1
    return result


def _hasse_bounds(p: int) -> tuple[int, int, int]:
    root = math.isqrt(4 * p)
    return p + 1 - root, p + 1 + root, root


@register_generator
class EllipticCurveGenerator(L3SpecGenerator):
    generator_id = "msc11_elliptic_curve_v1"
    verifier_id = "msc11_elliptic_curve_verifier_v1"
    msc_codes = ("11G05",)
    msc_primary = "11"
    branch_name = "number_theory_elliptic_curves"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_elliptic_curve_family"
    seed_scope = "msc11_elliptic_curve_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        while True:
            p = rng.choice(_ELLIPTIC_PRIMES)
            a = rng.randrange(p)
            b = rng.randrange(p)
            if (4 * a * a * a + 27 * b * b) % p:
                break
        points = _enumerate_points(p, a, b)
        point = points[rng.randrange(len(points))]
        scalar_bound = min(1000, 10 * difficulty)
        scalar = rng.randint(0, scalar_bound)
        scalar_result = _scalar_multiple(point, scalar, p, a)
        chain: list[Point] = [None]
        for _ in range(scalar):
            chain.append(_add_points(chain[-1], point, p, a))
        if chain[-1] != scalar_result:
            raise ValueError("scalar multiplication algorithms disagree")
        hasse_lower, hasse_upper, _ = _hasse_bounds(p)
        point_count = len(points)
        hasse_holds = hasse_lower <= point_count <= hasse_upper
        answer = {
            "curve": {"p": p, "a": a, "b": b},
            "point_count": point_count,
            "points": _points_json(points),
            "scalar_multiple": _point_json(scalar_result),
            "hasse_lower": hasse_lower,
            "hasse_upper": hasse_upper,
            "hasse_holds": hasse_holds,
        }
        spec = {
            "spec_version": 1,
            "task_type": "elliptic_curve",
            "inputs": {
                "p": p,
                "a": a,
                "b": b,
                "P": _point_json(point),
                "k": scalar,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "curve",
                    "point_count",
                    "points",
                    "scalar_multiple",
                    "hasse_lower",
                    "hasse_upper",
                    "hasse_holds",
                ],
            },
        }
        steps = (
            step_text(
                "point_enumeration",
                value=_points_json(points),
                point_count=point_count,
            ),
            step_text(
                "point_addition_chain",
                value=_points_json(chain),
                point=_point_json(point),
                k=scalar,
            ),
            step_text(
                "scalar_multiplication",
                value=_point_json(scalar_result),
                point=_point_json(point),
                k=scalar,
            ),
            step_text(
                "hasse_check",
                hasse_lower=hasse_lower,
                hasse_upper=hasse_upper,
                hasse_holds=hasse_holds,
            ),
        )
        structure_key = (
            f"elliptic_curve:p={p}:a={a}:b={b}:P={json_answer(_point_json(point))}:k={scalar}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        intro = (
            "A finite elliptic-curve group is being audited for exact point arithmetic. "
            if word
            else ""
        )
        return (
            f"{intro}Over the prime field F_p with p = {values['p']}, consider the "
            f"nonsingular elliptic curve E: y^2 = x^3 + a*x + b with "
            f"a = {values['a']} and b = {values['b']}. Affine points are encoded "
            "as [x,y] with 0 <= x,y < p, and the point at infinity O is encoded "
            "as JSON null. Enumerate every affine point, sort the list "
            "lexicographically by (x,y), and put null last. point_count is the "
            "length of this complete list, including O. For P = "
            f"{json_answer(values['P'])} and k = {values['k']}, compute the "
            "group scalar multiple k*P using the usual chord-and-tangent law "
            "(P + (-P) = O, and k = 0 gives O). Define the integer Hasse "
            "bounds by hasse_lower = p + 1 - floor(2*sqrt(p)) and hasse_upper = "
            "p + 1 + floor(2*sqrt(p)); hasse_holds states whether point_count "
            "lies between those two inclusive bounds. Return a JSON object with "
            "keys curve (the object {p,a,b}), point_count, points (sorted with "
            "null last), scalar_multiple (k*P, or null for O), hasse_lower, "
            "hasse_upper, and hasse_holds (boolean)."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class EllipticCurveWordProblemGenerator(EllipticCurveGenerator):
    generator_id = "msc11_elliptic_curve_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)


def _basis_labels(mode: str, first_d: int, second_d: int | None = None) -> list[str]:
    if mode == "quadratic":
        return ["1", f"sqrt({first_d})"]
    if second_d is None:
        raise ValueError("biquadratic basis requires two parameters")
    return [
        "1",
        f"sqrt({first_d})",
        f"sqrt({second_d})",
        f"sqrt({first_d * second_d})",
    ]


def _basis_product(
    mode: str,
    first_d: int,
    second_d: int | None,
    left: int,
    right: int,
) -> dict[int, Fraction]:
    if left == 0:
        return {right: Fraction(1)}
    if right == 0:
        return {left: Fraction(1)}
    if mode == "quadratic":
        if left == right == 1:
            return {0: Fraction(first_d)}
        raise ValueError("invalid quadratic basis product")
    if second_d is None:
        raise ValueError("biquadratic product requires two parameters")
    low, high = sorted((left, right))
    if (low, high) == (1, 1):
        return {0: Fraction(first_d)}
    if (low, high) == (2, 2):
        return {0: Fraction(second_d)}
    if (low, high) == (3, 3):
        return {0: Fraction(first_d * second_d)}
    if (low, high) == (1, 2):
        return {3: Fraction(1)}
    if (low, high) == (1, 3):
        return {2: Fraction(first_d)}
    if (low, high) == (2, 3):
        return {1: Fraction(second_d)}
    raise ValueError("invalid biquadratic basis product")


def _multiplication_matrix(
    mode: str,
    first_d: int,
    second_d: int | None,
    coefficients: list[Fraction],
) -> list[list[Fraction]]:
    size = len(coefficients)
    columns: list[list[Fraction]] = []
    for basis_index in range(size):
        column = [Fraction(0) for _ in range(size)]
        for coefficient_index, coefficient in enumerate(coefficients):
            if not coefficient:
                continue
            for row_index, factor in _basis_product(
                mode,
                first_d,
                second_d,
                coefficient_index,
                basis_index,
            ).items():
                column[row_index] += coefficient * factor
        columns.append(column)
    return [
        [columns[column_index][row_index] for column_index in range(size)]
        for row_index in range(size)
    ]


def _sympy_matrix(matrix: list[list[Fraction]]) -> sp.Matrix:
    return sp.Matrix(
        [[sp.Rational(value.numerator, value.denominator) for value in row] for row in matrix]
    )


def _fraction_from_sympy(value: sp.Expr) -> Fraction:
    exact = sp.Rational(value)
    return Fraction(int(exact.p), int(exact.q))


def _minimal_polynomial(matrix: sp.Matrix) -> tuple[list[Fraction], sp.Poly]:
    variable = sp.symbols("t")
    characteristic = sp.Poly(matrix.charpoly(variable).as_expr(), variable)
    squarefree = characteristic.sqf_part()
    expression = sp.expand(squarefree.as_expr() / squarefree.LC())
    polynomial = sp.Poly(expression, variable)
    descending = polynomial.all_coeffs()
    ascending = [_fraction_from_sympy(value) for value in reversed(descending)]
    return ascending, polynomial


@register_generator
class FieldExtensionGenerator(L3SpecGenerator):
    generator_id = "msc12_field_extension_v1"
    verifier_id = "msc12_field_extension_verifier_v1"
    msc_codes = ("12F10",)
    msc_primary = "12"
    branch_name = "number_theory_field_extensions"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc12_field_extension_family"
    seed_scope = "msc12_field_extension_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = rng.choice(("quadratic", "biquadratic"))
        coefficient_bound = min(20, 2 + difficulty)
        size = 2 if mode == "quadratic" else 4
        coefficients = [
            Fraction(
                rng.randint(-coefficient_bound, coefficient_bound),
                rng.randint(1, coefficient_bound),
            )
            for _ in range(size)
        ]
        if rng.randrange(10) == 0:
            coefficients = [Fraction(0) for _ in coefficients]
        elif rng.randrange(6) == 0:
            for index in range(1, size):
                coefficients[index] = Fraction(0)

        if mode == "quadratic":
            first_d = rng.choice(_FIELD_D_VALUES)
            second_d = None
            inputs: dict[str, Any] = {
                "mode": mode,
                "d": first_d,
                "coefficients": [fraction_text(value) for value in coefficients],
            }
        else:
            first_d, second_d = rng.sample(_FIELD_D_VALUES, 2)
            inputs = {
                "mode": mode,
                "d1": first_d,
                "d2": second_d,
                "coefficients": [fraction_text(value) for value in coefficients],
            }
        basis = _basis_labels(mode, first_d, second_d)
        matrix = _multiplication_matrix(mode, first_d, second_d, coefficients)
        exact_matrix = _sympy_matrix(matrix)
        minimal_polynomial, _ = _minimal_polynomial(exact_matrix)
        degree = len(minimal_polynomial) - 1
        trace = sum((matrix[index][index] for index in range(size)), Fraction(0))
        norm = _fraction_from_sympy(exact_matrix.det())
        inverse: list[Fraction] | None
        if norm == 0:
            inverse = None
        else:
            unit = sp.Matrix([1] + [0] * (size - 1))
            try:
                solution = exact_matrix.LUsolve(unit)
            except ValueError as exc:
                raise ValueError("nonzero field element has no inverse") from exc
            inverse = [_fraction_from_sympy(value) for value in solution]
            check = exact_matrix * solution
            if list(check) != [1] + [0] * (size - 1):
                raise ValueError("inverse coordinates failed the multiplication check")
        answer = {
            "mode": mode,
            "basis": basis,
            "degree": degree,
            "minimal_polynomial": [fraction_text(value) for value in minimal_polynomial],
            "trace": fraction_text(trace),
            "norm": fraction_text(norm),
            "inverse_coordinates": (
                None if inverse is None else [fraction_text(value) for value in inverse]
            ),
        }
        matrix_text = _matrix_to_strings(matrix)
        minimal_text = [fraction_text(value) for value in minimal_polynomial]
        inverse_text = None if inverse is None else [fraction_text(value) for value in inverse]
        steps = (
            step_text("multiplication_matrix", value=matrix_text, basis=basis),
            step_text(
                "minimal_polynomial",
                value=minimal_text,
                degree=degree,
            ),
            step_text(
                "trace_norm_inverse",
                trace=fraction_text(trace),
                norm=fraction_text(norm),
                inverse_coordinates=inverse_text,
            ),
        )
        spec = {
            "spec_version": 1,
            "task_type": "field_extension",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "mode",
                    "basis",
                    "degree",
                    "minimal_polynomial",
                    "trace",
                    "norm",
                    "inverse_coordinates",
                ],
            },
        }
        structure_key = (
            f"field_extension:mode={mode}:d1={first_d}:d2={second_d}:"
            f"coefficients={json_answer(inputs['coefficients'])}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        mode = values["mode"]
        coefficients = values["coefficients"]
        if mode == "quadratic":
            d_value = values["d"]
            field = f"Q(sqrt({d_value}))"
            basis = _basis_labels(mode, d_value)
            definitions = f"d = {d_value}"
        else:
            first_d = values["d1"]
            second_d = values["d2"]
            field = f"Q(sqrt({first_d}),sqrt({second_d}))"
            basis = _basis_labels(mode, first_d, second_d)
            definitions = f"d1 = {first_d}, d2 = {second_d}"
        intro = "A field-arithmetic certificate must describe one exact element. " if word else ""
        return (
            f"{intro}Work in the number field {field} over Q, with {definitions} "
            f"and ordered basis B = {basis}. Let alpha be the element whose "
            f"coordinate list is {coefficients} in this basis. Define the "
            "multiplication matrix M by putting the coordinates of "
            "alpha*B[j] in column j (columns and rows are zero-based). Let "
            "p_alpha(t) be the monic squarefree part of det(t*I - M), and let "
            "degree be deg(p_alpha). trace is the matrix trace of M, norm is "
            "det(M), and inverse_coordinates is the coordinate list c such "
            "that sum_j c[j]*B[j] = alpha^(-1), or null when alpha = 0. "
            "Return a JSON object with keys mode, basis, degree (the minimal-"
            "polynomial degree), minimal_polynomial (ascending monic "
            "coefficients as exact rational strings), trace (exact rational "
            "string), norm (exact rational string), and inverse_coordinates."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class FieldExtensionWordProblemGenerator(FieldExtensionGenerator):
    generator_id = "msc12_field_extension_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)
