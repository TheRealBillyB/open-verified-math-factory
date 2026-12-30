from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value, parse_bounded_fraction

Point = tuple[int, int] | None

MAX_SMITH_DIMENSION = 5
MAX_SMITH_ENTRY = 30
MAX_ELLIPTIC_PRIME = 200
MAX_ELLIPTIC_SCALAR = 1000
MAX_FIELD_COEFFICIENT_PART = 20

_FIELD_D_VALUES = (2, 3, 5, 6, 7, 10, 11, 13, 14, 15)


def _bounded_integer(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    exact = fraction_value(value, label=label)
    if exact.denominator != 1 or not minimum <= exact.numerator <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum}, {maximum}]")
    return exact.numerator


def _matrix_to_strings(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _normalize_exact(value: object) -> object:
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("number", Fraction(value))
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is not None:
            return ("number", parsed)
        return ("string", value)
    if isinstance(value, list):
        return ("list", tuple(_normalize_exact(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((key, _normalize_exact(item)) for key, item in value.items())),
        )
    raise CandidateParseError("answer contains a non-exact JSON value")


def _assert_exact_json_equal(candidate: object, expected: object, *, label: str) -> None:
    if _normalize_exact(candidate) != _normalize_exact(expected):
        raise CandidateParseError(f"{label} does not match")


class _NullSafeL3SpecVerifierBase(L3SpecVerifierBase):
    """L3 verifier with exact JSON-null support for geometric and field answers."""

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        expected_answer, expected_steps = self.derive_solution(spec)
        candidate = parse_json_answer(candidate_answer)
        _assert_exact_json_equal(candidate, expected_answer, label="candidate answer")
        checks = ["answer_verified"]
        if steps:
            if isinstance(steps, str) or len(steps) != len(expected_steps):
                raise CandidateParseError("step count does not match the derivation")
            for index, (supplied, expected) in enumerate(zip(steps, expected_steps, strict=True)):
                try:
                    supplied_value = parse_json_answer(supplied)
                    expected_value = parse_json_answer(expected)
                except CandidateParseError as exc:
                    raise CandidateParseError(f"step {index} is not valid canonical JSON") from exc
                _assert_exact_json_equal(
                    supplied_value,
                    expected_value,
                    label=f"step {index}",
                )
            checks.extend(("steps_parsed", "steps_verified"))
            level = VerificationLevel.L3_STEPS_SYMBOLIC
        else:
            level = VerificationLevel.L2_ANSWER_SYMBOLIC
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=checks,
        )


def _spec_header(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


@register_verifier
class SmithNormalFormVerifier(_NullSafeL3SpecVerifierBase):
    verifier_id = "msc11_smith_normal_form_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "smith_normal_form")
        row_count = _bounded_integer(
            inputs.get("m"),
            label="m",
            minimum=2,
            maximum=MAX_SMITH_DIMENSION,
        )
        column_count = _bounded_integer(
            inputs.get("n"),
            label="n",
            minimum=2,
            maximum=MAX_SMITH_DIMENSION,
        )
        raw_matrix = inputs.get("matrix")
        if not isinstance(raw_matrix, list) or len(raw_matrix) != row_count:
            raise CandidateParseError("matrix row count does not match m")
        matrix: list[list[int]] = []
        for row_index, raw_row in enumerate(raw_matrix):
            if not isinstance(raw_row, list) or len(raw_row) != column_count:
                raise CandidateParseError(f"matrix row {row_index} length does not match n")
            matrix.append(
                [
                    _bounded_integer(
                        entry,
                        label=f"matrix[{row_index}][{column_index}]",
                        minimum=-MAX_SMITH_ENTRY,
                        maximum=MAX_SMITH_ENTRY,
                    )
                    for column_index, entry in enumerate(raw_row)
                ]
            )

        determinantal_divisors: list[int] = []
        rank = 0
        for order in range(1, min(row_count, column_count) + 1):
            divisor = 0
            for rows in combinations(range(row_count), order):
                for columns in combinations(range(column_count), order):
                    minor = [[matrix[row][column] for column in columns] for row in rows]
                    determinant = int(sp.Matrix(minor).det())
                    divisor = math.gcd(divisor, abs(determinant))
            if divisor == 0:
                break
            determinantal_divisors.append(divisor)
            rank = order

        invariant_factors: list[int] = []
        previous = 1
        for divisor in determinantal_divisors:
            if divisor % previous:
                raise CandidateParseError("determinantal divisors do not form a divisibility chain")
            invariant_factors.append(divisor // previous)
            previous = divisor

        smith_diagonal = [[0 for _ in range(column_count)] for _ in range(row_count)]
        for index, invariant in enumerate(invariant_factors):
            smith_diagonal[index][index] = invariant

        determinant = int(sp.Matrix(matrix).det()) if row_count == column_count else None
        is_unimodular = determinant is not None and abs(determinant) == 1
        diagonal_product = math.prod(invariant_factors)
        answer = {
            "determinantal_divisors": determinantal_divisors,
            "invariant_factors": invariant_factors,
            "rank": rank,
            "smith_diagonal": smith_diagonal,
            "determinant": determinant,
            "is_unimodular": is_unimodular,
            "diagonal_product": diagonal_product,
        }
        steps = (
            step_text(
                "determinantal_divisors",
                value=determinantal_divisors,
                rank=rank,
            ),
            step_text(
                "invariant_factors",
                value=invariant_factors,
                smith_diagonal=smith_diagonal,
            ),
            step_text(
                "determinant_check",
                determinant=determinant,
                is_unimodular=is_unimodular,
                diagonal_product=diagonal_product,
            ),
        )
        return answer, steps


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    return all(value % divisor for divisor in range(2, math.isqrt(value) + 1))


def _point_json(point: Point) -> list[int] | None:
    return None if point is None else [point[0], point[1]]


def _points_json(points: list[Point]) -> list[list[int] | None]:
    return [_point_json(point) for point in points]


def _enumerate_points_independently(p: int, a: int, b: int) -> list[Point]:
    points: list[Point] = []
    for x_value in range(p):
        right_side = (x_value * x_value * x_value + a * x_value + b) % p
        for y_value in range(p):
            if (y_value * y_value - right_side) % p == 0:
                points.append((x_value, y_value))
    points.sort()
    points.append(None)
    return points


def _point_inverse(point: Point, p: int) -> Point:
    if point is None:
        return None
    return point[0], (-point[1]) % p


def _add_points_independently(left: Point, right: Point, p: int, a: int) -> Point:
    if left is None:
        return right
    if right is None:
        return left
    x_left, y_left = left
    x_right, y_right = right
    if x_left == x_right:
        if right == _point_inverse(left, p):
            return None
        if left != right:
            raise CandidateParseError("invalid same-x point addition")
        slope = (3 * x_left * x_left + a) * pow(2 * y_left, -1, p) % p
    else:
        slope = (y_right - y_left) * pow(x_right - x_left, -1, p) % p
    x_result = (slope * slope - x_left - x_right) % p
    y_result = (slope * (x_left - x_result) - y_left) % p
    return x_result, y_result


def _scalar_multiple_independently(
    point: Point,
    scalar: int,
    p: int,
    a: int,
) -> Point:
    if scalar == 0 or point is None:
        return None
    result: Point = None
    for bit in bin(scalar)[2:]:
        result = _add_points_independently(result, result, p, a)
        if bit == "1":
            result = _add_points_independently(result, point, p, a)
    return result


def _hasse_bounds(p: int) -> tuple[int, int]:
    root = math.isqrt(4 * p)
    return p + 1 - root, p + 1 + root


@register_verifier
class EllipticCurveVerifier(_NullSafeL3SpecVerifierBase):
    verifier_id = "msc11_elliptic_curve_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "elliptic_curve")
        p = _bounded_integer(
            inputs.get("p"),
            label="p",
            minimum=3,
            maximum=MAX_ELLIPTIC_PRIME,
        )
        if not _is_prime(p):
            raise CandidateParseError("p must be prime")
        a = _bounded_integer(inputs.get("a"), label="a", minimum=0, maximum=p - 1)
        b = _bounded_integer(inputs.get("b"), label="b", minimum=0, maximum=p - 1)
        if (4 * a * a * a + 27 * b * b) % p == 0:
            raise CandidateParseError("elliptic curve must be nonsingular")
        scalar = _bounded_integer(
            inputs.get("k"),
            label="k",
            minimum=0,
            maximum=MAX_ELLIPTIC_SCALAR,
        )
        raw_point = inputs.get("P")
        if raw_point is None:
            point: Point = None
        else:
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise CandidateParseError("P must be null or an [x,y] pair")
            point = (
                _bounded_integer(raw_point[0], label="P.x", minimum=0, maximum=p - 1),
                _bounded_integer(raw_point[1], label="P.y", minimum=0, maximum=p - 1),
            )
            if (point[1] * point[1] - point[0] ** 3 - a * point[0] - b) % p:
                raise CandidateParseError("P is not on the curve")

        points = _enumerate_points_independently(p, a, b)
        affine_points = [candidate for candidate in points if candidate is not None]
        if point is not None and point not in affine_points:
            raise CandidateParseError("P is not in the affine point set")
        scalar_result = _scalar_multiple_independently(point, scalar, p, a)
        chain: list[Point] = [None]
        for _ in range(scalar):
            chain.append(_add_points_independently(chain[-1], point, p, a))
        if chain[-1] != scalar_result:
            raise CandidateParseError("scalar multiplication consistency check failed")
        hasse_lower, hasse_upper = _hasse_bounds(p)
        point_count = len(points)
        hasse_holds = hasse_lower <= point_count <= hasse_upper
        if hasse_holds != ((point_count - (p + 1)) * (point_count - (p + 1)) <= 4 * p):
            raise CandidateParseError("Hasse interval check is inconsistent")
        answer = {
            "curve": {"p": p, "a": a, "b": b},
            "point_count": point_count,
            "points": _points_json(points),
            "scalar_multiple": _point_json(scalar_result),
            "hasse_lower": hasse_lower,
            "hasse_upper": hasse_upper,
            "hasse_holds": hasse_holds,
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
        return answer, steps


def _basis_labels(mode: str, first_d: int, second_d: int | None = None) -> list[str]:
    if mode == "quadratic":
        return ["1", f"sqrt({first_d})"]
    if second_d is None:
        raise CandidateParseError("biquadratic basis requires two parameters")
    return [
        "1",
        f"sqrt({first_d})",
        f"sqrt({second_d})",
        f"sqrt({first_d * second_d})",
    ]


def _multiplication_matrix_independently(
    mode: str,
    first_d: int,
    second_d: int | None,
    coefficients: list[Fraction],
) -> list[list[Fraction]]:
    if mode == "quadratic":
        a_value, b_value = coefficients
        columns = [
            [a_value, b_value],
            [b_value * first_d, a_value],
        ]
    else:
        if second_d is None:
            raise CandidateParseError("biquadratic multiplication requires two parameters")
        a_value, b_value, c_value, e_value = coefficients
        product_d = first_d * second_d
        columns = [
            [a_value, b_value, c_value, e_value],
            [b_value * first_d, a_value, e_value * first_d, c_value],
            [c_value * second_d, e_value * second_d, a_value, b_value],
            [e_value * product_d, c_value * second_d, b_value * first_d, a_value],
        ]
    size = len(coefficients)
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


def _minimal_polynomial_independently(matrix: sp.Matrix) -> tuple[list[Fraction], sp.Poly]:
    variable = sp.symbols("t")
    characteristic = sp.Poly(matrix.charpoly(variable).as_expr(), variable)
    derivative = characteristic.diff()
    repeated_part = sp.gcd(characteristic, derivative)
    quotient = sp.cancel(characteristic.as_expr() / repeated_part.as_expr())
    polynomial = sp.Poly(sp.expand(quotient), variable)
    polynomial = sp.Poly(
        sp.expand(polynomial.as_expr() / polynomial.LC()),
        variable,
    )
    descending = polynomial.all_coeffs()
    ascending = [_fraction_from_sympy(value) for value in reversed(descending)]
    return ascending, polynomial


def _check_minimal_polynomial(matrix: sp.Matrix, polynomial: sp.Poly) -> None:
    if polynomial.LC() != 1:
        raise CandidateParseError("minimal polynomial must be monic")
    if sp.gcd(polynomial, polynomial.diff()).degree() > 0:
        raise CandidateParseError("minimal polynomial must be squarefree")
    size = matrix.rows
    variable = sp.symbols("t")
    coefficients = [
        sp.Rational(value) for value in reversed(sp.Poly(polynomial, variable).all_coeffs())
    ]
    evaluated = sp.zeros(size)
    identity = sp.eye(size)
    for coefficient in reversed(coefficients):
        evaluated = evaluated * matrix + coefficient * identity
    if evaluated != sp.zeros(size):
        raise CandidateParseError("minimal polynomial does not annihilate multiplication")


@register_verifier
class FieldExtensionVerifier(_NullSafeL3SpecVerifierBase):
    verifier_id = "msc12_field_extension_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "field_extension")
        mode = inputs.get("mode")
        if mode not in ("quadratic", "biquadratic"):
            raise CandidateParseError("unknown field-extension mode")
        if mode == "quadratic":
            first_d = _bounded_integer(
                inputs.get("d"),
                label="d",
                minimum=min(_FIELD_D_VALUES),
                maximum=max(_FIELD_D_VALUES),
            )
            if first_d not in _FIELD_D_VALUES:
                raise CandidateParseError("d is outside the supported squarefree set")
            second_d = None
            expected_size = 2
        else:
            first_d = _bounded_integer(
                inputs.get("d1"),
                label="d1",
                minimum=min(_FIELD_D_VALUES),
                maximum=max(_FIELD_D_VALUES),
            )
            second_d = _bounded_integer(
                inputs.get("d2"),
                label="d2",
                minimum=min(_FIELD_D_VALUES),
                maximum=max(_FIELD_D_VALUES),
            )
            if (
                first_d not in _FIELD_D_VALUES
                or second_d not in _FIELD_D_VALUES
                or first_d == second_d
            ):
                raise CandidateParseError("d1 and d2 must be distinct supported values")
            expected_size = 4

        raw_coefficients = inputs.get("coefficients")
        if not isinstance(raw_coefficients, list) or len(raw_coefficients) != expected_size:
            raise CandidateParseError("coefficient count does not match the field basis")
        coefficients: list[Fraction] = []
        for index, raw_value in enumerate(raw_coefficients):
            value = fraction_value(raw_value, label=f"coefficients[{index}]")
            if (
                abs(value.numerator) > MAX_FIELD_COEFFICIENT_PART
                or value.denominator > MAX_FIELD_COEFFICIENT_PART
            ):
                raise CandidateParseError("field coefficient exceeds the exact bound")
            coefficients.append(value)

        basis = _basis_labels(mode, first_d, second_d)
        matrix = _multiplication_matrix_independently(
            mode,
            first_d,
            second_d,
            coefficients,
        )
        exact_matrix = _sympy_matrix(matrix)
        minimal_polynomial, polynomial = _minimal_polynomial_independently(exact_matrix)
        _check_minimal_polynomial(exact_matrix, polynomial)
        degree = len(minimal_polynomial) - 1
        trace = sum(
            (matrix[index][index] for index in range(expected_size)),
            Fraction(0),
        )
        norm = _fraction_from_sympy(exact_matrix.det())

        inverse: list[Fraction] | None
        if norm == 0:
            inverse = None
        else:
            unit = sp.Matrix([1] + [0] * (expected_size - 1))
            try:
                solution = exact_matrix.LUsolve(unit)
            except ValueError as exc:
                raise CandidateParseError("multiplication matrix is not invertible") from exc
            inverse = [_fraction_from_sympy(value) for value in solution]
            product = exact_matrix * solution
            if list(product) != [1] + [0] * (expected_size - 1):
                raise CandidateParseError("inverse coordinates do not multiply to one")

        matrix_text = _matrix_to_strings(matrix)
        minimal_text = [fraction_text(value) for value in minimal_polynomial]
        inverse_text = None if inverse is None else [fraction_text(value) for value in inverse]
        answer = {
            "mode": mode,
            "basis": basis,
            "degree": degree,
            "minimal_polynomial": minimal_text,
            "trace": fraction_text(trace),
            "norm": fraction_text(norm),
            "inverse_coordinates": inverse_text,
        }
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
        return answer, steps
