from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value, parse_bounded_fraction

_X = sp.Symbol("x")
_Y = sp.Symbol("y")
_T = sp.Symbol("t")
_POLYNOMIAL_BOUND = 100
_MATRIX_BOUND = 10_000


def _bounded_integer(value: object, *, label: str, bound: int) -> int:
    parsed = fraction_value(value, label=label)
    if parsed.denominator != 1:
        raise CandidateParseError(f"{label} must be an integer")
    result = int(parsed.numerator)
    if abs(result) > bound:
        raise CandidateParseError(f"{label} exceeds the coefficient bound")
    return result


def _trim(coefficients: list[int]) -> list[int]:
    result = list(coefficients)
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result or [0]


def _polynomial_coefficients(
    value: object,
    *,
    label: str,
    allow_zero: bool,
    minimum_degree: int,
) -> list[int]:
    if not isinstance(value, list) or not 1 <= len(value) <= 7:
        raise CandidateParseError(f"{label} must be a coefficient list of degree at most 6")
    coefficients = [
        _bounded_integer(item, label=f"{label} coefficient", bound=_POLYNOMIAL_BOUND)
        for item in value
    ]
    coefficients = _trim(coefficients)
    if coefficients == [0]:
        if allow_zero:
            return coefficients
        raise CandidateParseError(f"{label} must be nonzero")
    if len(coefficients) - 1 < minimum_degree:
        raise CandidateParseError(f"{label} has too small degree")
    return coefficients


def _bivariate_coefficients(value: object, *, label: str) -> list[list[int]]:
    if not isinstance(value, list) or not 1 <= len(value) <= 7:
        raise CandidateParseError(f"{label} must have between 1 and 7 rows")
    width: int | None = None
    matrix: list[list[int]] = []
    for row_index, row in enumerate(value):
        if not isinstance(row, list) or not 1 <= len(row) <= 7:
            raise CandidateParseError(f"{label} row {row_index} has an invalid width")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise CandidateParseError(f"{label} must be rectangular")
        matrix.append(
            [
                _bounded_integer(
                    item,
                    label=f"{label} coefficient",
                    bound=_POLYNOMIAL_BOUND,
                )
                for item in row
            ]
        )
    if all(item == 0 for row in matrix for item in row):
        raise CandidateParseError(f"{label} must be nonzero")
    x_degree = max(
        (column for column in range(width or 0) if any(row[column] for row in matrix)),
        default=0,
    )
    if x_degree < 1:
        raise CandidateParseError(f"{label} must have positive x-degree")
    return matrix


def _sylvester_integer_matrix(first: list[int], second: list[int]) -> list[list[int]]:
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
    return sp.gcd(
        sp.Poly(list(reversed(first)), _X),
        sp.Poly(list(reversed(second)), _X),
    ).monic()


def _distinct_common_root_count(gcd_poly: sp.Poly) -> int:
    degree = int(gcd_poly.degree())
    if degree <= 0:
        return 0
    repeated = sp.Poly(sp.gcd(gcd_poly, gcd_poly.diff()), _X)
    return degree - int(repeated.degree())


def _derive_univariate(
    first: list[int],
    second: list[int],
    third: list[int],
) -> tuple[dict[str, object], tuple[str, ...]]:
    sylvester = _sylvester_integer_matrix(first, second)
    resultant = _determinant_bareiss(sylvester)
    if int(sp.Matrix(sylvester).det()) != resultant:
        raise CandidateParseError("Sylvester determinant computation disagrees")

    gcd_poly = _monic_gcd(first, second)
    gcd_degree = int(gcd_poly.degree())
    gcd_coefficients = [_as_fraction(value) for value in gcd_poly.all_coeffs()[::-1]]
    common_root_count = _distinct_common_root_count(gcd_poly)
    remainder_poly = sp.rem(sp.Poly(list(reversed(third)), _X), gcd_poly)
    remainder = [_as_fraction(value) for value in remainder_poly.all_coeffs()[::-1]]
    h_in_ideal = not any(remainder)
    remainder_text = [fraction_text(value) for value in remainder]
    answer = {
        "resultant": resultant,
        "gcd_degree": gcd_degree,
        "common_root_count": common_root_count,
        "h_remainder_mod_gcd": remainder_text,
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
            value=remainder_text,
            h_in_ideal=h_in_ideal,
        ),
    )
    return answer, steps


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


def _bivariate_polynomial(matrix: list[list[int]]) -> sp.Poly:
    expression = 0
    for y_power, row in enumerate(matrix):
        for x_power, coefficient in enumerate(row):
            if coefficient:
                expression += coefficient * _X**x_power * _Y**y_power
    return sp.Poly(expression, _X, _Y)


def _check_bivariate_sylvester(
    sylvester: sp.Matrix,
    resultant: sp.Expr,
) -> None:
    """Cross-check the elimination resultant against its Sylvester determinant."""
    size = sylvester.rows
    if size <= 6:
        determinant = sp.expand(sylvester.det())
        if sp.expand(determinant - resultant) != 0:
            raise CandidateParseError("bivariate Sylvester determinant disagrees")
        return
    for y_value in (0, 1):
        evaluated_matrix = sp.Matrix(
            [
                [sp.expand(entry).subs(_Y, y_value) for entry in sylvester.row(row)]
                for row in range(size)
            ]
        )
        determinant_value = int(evaluated_matrix.det())
        resultant_value = int(sp.expand(resultant).subs(_Y, y_value))
        if determinant_value != resultant_value:
            raise CandidateParseError("bivariate Sylvester evaluation disagrees")


def _derive_bivariate(
    first: list[list[int]],
    second: list[list[int]],
) -> tuple[dict[str, object], tuple[str, ...]]:
    first_poly = _bivariate_polynomial(first)
    second_poly = _bivariate_polynomial(second)
    resultant = sp.resultant(first_poly, second_poly, _X)
    resultant_poly = sp.Poly(sp.expand(resultant), _Y)
    coefficients = [int(value) for value in resultant_poly.all_coeffs()[::-1]]
    if len(coefficients) > 73:
        raise CandidateParseError("resultant polynomial exceeds the safe degree bound")
    if any(coefficients):
        sylvester = _sylvester_polynomial_matrix(first, second)
        sign = 0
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
                sign = 1
                break
            if determinant_value == -resultant_value:
                sign = -1
                break
            raise CandidateParseError("resultant differs from Sylvester determinant")
        if sign == 0:
            raise CandidateParseError("could not determine resultant sign")
        coefficients = [sign * coefficient for coefficient in coefficients]
    resultant_y = coefficients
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
    return answer, steps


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


def _special_circulant(inputs: Mapping[str, Any]) -> list[list[int]]:
    size = _bounded_integer(inputs.get("n"), label="circulant size", bound=4)
    if size not in {2, 3, 4}:
        raise CandidateParseError("circulant size must be 2, 3, or 4")
    a_value = _bounded_integer(
        inputs.get("a"),
        label="circulant a",
        bound=_MATRIX_BOUND,
    )
    b_value = _bounded_integer(
        inputs.get("b"),
        label="circulant b",
        bound=_MATRIX_BOUND,
    )
    c_value = _bounded_integer(
        inputs.get("c", 0),
        label="circulant c",
        bound=_MATRIX_BOUND,
    )
    if size < 4 and c_value != 0:
        raise CandidateParseError("c is only a parameter for the 4x4 circulant")
    return _circulant_matrix(size, a_value, b_value, c_value)


def _special_toeplitz(inputs: Mapping[str, Any]) -> list[list[int]]:
    size = _bounded_integer(inputs.get("n", 2), label="Toeplitz size", bound=2)
    if size != 2:
        raise CandidateParseError("only the 2x2 Toeplitz mode is supported")
    a_value = _bounded_integer(inputs.get("a"), label="Toeplitz a", bound=_MATRIX_BOUND)
    b_value = _bounded_integer(inputs.get("b"), label="Toeplitz b", bound=_MATRIX_BOUND)
    c_value = _bounded_integer(inputs.get("c"), label="Toeplitz c", bound=_MATRIX_BOUND)
    return [[a_value, b_value], [c_value, a_value]]


def _raw_block(value: object, *, label: str) -> list[list[int]]:
    if not isinstance(value, list) or len(value) not in {1, 2}:
        raise CandidateParseError(f"{label} must have size 1 or 2")
    size = len(value)
    block: list[list[int]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != size:
            raise CandidateParseError(f"{label} must be square")
        block.append(
            [
                _bounded_integer(
                    item,
                    label=f"{label} entry",
                    bound=_MATRIX_BOUND,
                )
                for item in row
            ]
        )
    if size == 2 and block[0][1] != block[1][0]:
        raise CandidateParseError(f"{label} must be symmetric")
    return block


def _parameter_block(value: Mapping[str, Any], *, label: str) -> list[list[int]]:
    kind = value.get("kind", value.get("type"))
    if kind in {"scalar", "1x1"}:
        scalar = _bounded_integer(
            value.get("value"),
            label=f"{label} scalar",
            bound=_MATRIX_BOUND,
        )
        return [[scalar]]
    if kind in {"symmetric_2x2", "2x2"}:
        center = _bounded_integer(
            value.get("center"),
            label=f"{label} center",
            bound=_MATRIX_BOUND,
        )
        diagonal_offset = _bounded_integer(
            value.get("offset", value.get("diagonal_offset")),
            label=f"{label} diagonal offset",
            bound=_MATRIX_BOUND,
        )
        off_diagonal = _bounded_integer(
            value.get("off_diagonal"),
            label=f"{label} off-diagonal",
            bound=_MATRIX_BOUND,
        )
        return [
            [center + diagonal_offset, off_diagonal],
            [off_diagonal, center - diagonal_offset],
        ]
    if "matrix" in value:
        return _raw_block(value["matrix"], label=label)
    raise CandidateParseError(f"{label} has an unknown block kind")


def _special_tridiagonal(inputs: Mapping[str, Any]) -> list[list[int]]:
    size = _bounded_integer(inputs.get("n"), label="tridiagonal size", bound=6)
    if not 2 <= size <= 6:
        raise CandidateParseError("tridiagonal size must be between 2 and 6")
    raw_blocks = inputs.get("blocks")
    if not isinstance(raw_blocks, list) or not raw_blocks:
        raise CandidateParseError("tridiagonal blocks must be a nonempty list")
    blocks: list[list[int]] = []
    for index, raw_block in enumerate(raw_blocks):
        label = f"block {index}"
        if isinstance(raw_block, Mapping):
            block = _parameter_block(raw_block, label=label)
        else:
            block = _raw_block(raw_block, label=label)
        if len(block) == 2 and any(abs(item) > _MATRIX_BOUND for row in block for item in row):
            raise CandidateParseError("tridiagonal block exceeds the coefficient bound")
        blocks.append(block)
    if sum(len(block) for block in blocks) != size:
        raise CandidateParseError("tridiagonal block sizes do not sum to n")
    if not any(len(block) == 2 for block in blocks):
        raise CandidateParseError("tridiagonal mode requires a 2x2 symmetric block")
    matrix = [[0] * size for _ in range(size)]
    offset = 0
    for block in blocks:
        for row, values in enumerate(block):
            for column, value in enumerate(values):
                if abs(value) > _MATRIX_BOUND:
                    raise CandidateParseError("tridiagonal matrix coefficient bound exceeded")
                matrix[offset + row][offset + column] = value
        offset += len(block)
    return matrix


def _matrix_details(matrix: list[list[int]]) -> dict[str, object]:
    size = len(matrix)
    if not 2 <= size <= 6:
        raise CandidateParseError("special matrix size must be between 2 and 6")
    if any(len(row) != size for row in matrix):
        raise CandidateParseError("special matrix must be square")
    if any(abs(value) > _MATRIX_BOUND for row in matrix for value in row):
        raise CandidateParseError("special matrix coefficient bound exceeded")

    sympy_matrix = sp.Matrix(matrix)
    determinant = int(sympy_matrix.det())
    trace = int(sympy_matrix.trace())
    characteristic = sympy_matrix.charpoly(_T)
    charpoly = [int(value) for value in characteristic.all_coeffs()]
    roots = sp.roots(characteristic.as_expr(), _T)
    if sum(roots.values()) != size:
        raise CandidateParseError("characteristic polynomial does not split completely")
    eigenvalues: list[tuple[Fraction, int]] = []
    for root, multiplicity in roots.items():
        if not root.is_Rational:
            raise CandidateParseError("special matrix has a nonrational eigenvalue")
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


@register_verifier
class ResultantMembershipVerifier(L3SpecVerifierBase):
    verifier_id = "msc13_resultant_membership_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "resultant_membership":
            raise CandidateParseError("unexpected task_type for resultant verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "univariate":
            first = _polynomial_coefficients(
                inputs.get("f"),
                label="f",
                allow_zero=False,
                minimum_degree=1,
            )
            second = _polynomial_coefficients(
                inputs.get("g"),
                label="g",
                allow_zero=False,
                minimum_degree=1,
            )
            third = _polynomial_coefficients(
                inputs.get("h"),
                label="h",
                allow_zero=True,
                minimum_degree=0,
            )
            return _derive_univariate(first, second, third)
        if mode == "bivariate":
            first_matrix = _bivariate_coefficients(inputs.get("f"), label="f")
            second_matrix = _bivariate_coefficients(inputs.get("g"), label="g")
            return _derive_bivariate(first_matrix, second_matrix)
        raise CandidateParseError("resultant mode must be univariate or bivariate")


def _normalize_nullable(value: object) -> object:
    """JSON normalization with an explicit null tag for nullable exact answers."""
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
        return ("list", tuple(_normalize_nullable(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((key, _normalize_nullable(item)) for key, item in value.items())),
        )
    raise CandidateParseError("answer contains a non-exact JSON value")


def _assert_nullable_json_equal(candidate: object, expected: object, *, label: str) -> None:
    if _normalize_nullable(candidate) != _normalize_nullable(expected):
        raise CandidateParseError(f"{label} does not match")


class _NullableL3SpecVerifierBase(L3SpecVerifierBase):
    """L3 verifier that admits JSON null as an exact answer value."""

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        expected_answer, expected_steps = self.derive_solution(spec)
        candidate = parse_json_answer(candidate_answer)
        _assert_nullable_json_equal(candidate, expected_answer, label="candidate answer")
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
                _assert_nullable_json_equal(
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


@register_verifier
class SpecialMatrixVerifier(_NullableL3SpecVerifierBase):
    verifier_id = "msc15_special_matrix_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "special_matrix":
            raise CandidateParseError("unexpected task_type for special-matrix verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "circulant":
            matrix = _special_circulant(inputs)
        elif mode == "toeplitz":
            matrix = _special_toeplitz(inputs)
        elif mode == "tridiagonal":
            matrix = _special_tridiagonal(inputs)
        else:
            raise CandidateParseError("unknown special-matrix mode")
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
        return answer, steps
