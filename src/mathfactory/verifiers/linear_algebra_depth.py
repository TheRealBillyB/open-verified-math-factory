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


def _matrix(value: object, *, label: str) -> list[list[Fraction]]:
    if not isinstance(value, list) or not 2 <= len(value) <= 6:
        raise CandidateParseError(f"{label} must be a square matrix")
    size = len(value)
    matrix = []
    for row in value:
        if not isinstance(row, list) or len(row) != size:
            raise CandidateParseError(f"{label} must be square")
        matrix.append([fraction_value(entry, label=f"{label} entry") for entry in row])
    return matrix


def _integer_matrix(value: object, *, label: str) -> list[list[Fraction]]:
    matrix = _matrix(value, label=label)
    for row in matrix:
        for entry in row:
            if entry.denominator != 1:
                raise CandidateParseError(f"{label} entries must be integers")
    return matrix


def _matrix_to_strings(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


@register_verifier
class MatrixInverseAdjugateVerifier(L3SpecVerifierBase):
    verifier_id = "msc15_matrix_inverse_adjugate_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "matrix_inverse_adjugate":
            raise CandidateParseError("unexpected task_type for inverse verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        matrix = _integer_matrix(inputs.get("matrix"), label="matrix")
        sympy_matrix = sp.Matrix(
            [[sp.Rational(value.numerator, value.denominator) for value in row] for row in matrix]
        )
        determinant = int(sympy_matrix.det())
        if determinant == 0:
            raise CandidateParseError("matrix must be nonsingular")
        adjugate = sympy_matrix.adjugate()
        inverse = sympy_matrix.inv()
        size = len(matrix)
        adjugate_values = [
            [int(adjugate[row, column]) for column in range(size)] for row in range(size)
        ]
        inverse_values = [
            [
                fraction_text(
                    Fraction(
                        int(inverse[row, column].p),
                        int(inverse[row, column].q),
                    )
                )
                for column in range(size)
            ]
            for row in range(size)
        ]
        answer = {
            "determinant": determinant,
            "adjugate": adjugate_values,
            "inverse": inverse_values,
        }
        steps = (
            step_text("determinant", value=determinant),
            step_text("adjugate", value=adjugate_values),
            step_text("inverse", value=inverse_values),
        )
        return answer, steps


def _lu_fraction(
    matrix: list[list[Fraction]],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    size = len(matrix)
    lower = [[Fraction(int(row == column)) for column in range(size)] for row in range(size)]
    upper = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for column in range(size):
        for row in range(column, size):
            upper[column][row] = matrix[column][row] - sum(
                (lower[column][k] * upper[k][row] for k in range(column)),
                Fraction(0),
            )
        if upper[column][column] == 0:
            raise CandidateParseError("matrix has a zero LU pivot")
        for row in range(column + 1, size):
            lower[row][column] = (
                matrix[row][column]
                - sum(
                    (lower[row][k] * upper[k][column] for k in range(column)),
                    Fraction(0),
                )
            ) / upper[column][column]
    return lower, upper


@register_verifier
class DeterminantLUVerifier(L3SpecVerifierBase):
    verifier_id = "msc15_determinant_lu_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "determinant_lu":
            raise CandidateParseError("unexpected task_type for LU verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        matrix = _matrix(inputs.get("matrix"), label="matrix")
        lower, upper = _lu_fraction(matrix)
        determinant = Fraction(1)
        for index in range(len(matrix)):
            determinant *= upper[index][index]
        lower_text = _matrix_to_strings(lower)
        upper_text = _matrix_to_strings(upper)
        answer = {
            "determinant": fraction_text(determinant),
            "L": lower_text,
            "U": upper_text,
        }
        steps = (
            step_text("lu_lower", value=lower_text),
            step_text("lu_upper", value=upper_text),
            step_text("determinant", value=fraction_text(determinant)),
        )
        return answer, steps


def _matmul_fraction(
    first: list[list[Fraction]],
    second: list[list[Fraction]],
) -> list[list[Fraction]]:
    size = len(first)
    return [
        [
            sum(
                (first[row][inner] * second[inner][column] for inner in range(size)),
                Fraction(0),
            )
            for column in range(size)
        ]
        for row in range(size)
    ]


def _dot(first: list[Fraction], second: list[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(first, second, strict=True)), Fraction(0))


def _sqrt(value: Fraction) -> Fraction:
    numerator = math.isqrt(value.numerator)
    denominator = math.isqrt(value.denominator)
    if numerator * numerator != value.numerator or denominator * denominator != value.denominator:
        raise CandidateParseError("expected an exact rational square")
    return Fraction(numerator, denominator)


def _cholesky(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    size = len(matrix)
    lower = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for row in range(size):
        for column in range(row + 1):
            value = matrix[row][column] - sum(
                (lower[row][k] * lower[column][k] for k in range(column)),
                Fraction(0),
            )
            if row == column:
                if value <= 0:
                    raise CandidateParseError("matrix is not positive definite")
                lower[row][column] = _sqrt(value)
            else:
                lower[row][column] = value / lower[column][column]
    return lower


def _qr(
    matrix: list[list[Fraction]],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    size = len(matrix)
    columns = [[matrix[row][column] for row in range(size)] for column in range(size)]
    q_columns: list[list[Fraction]] = []
    r_matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for column in range(size):
        vector = list(columns[column])
        for previous in range(column):
            r_matrix[previous][column] = _dot(q_columns[previous], columns[column])
            vector = [
                value - r_matrix[previous][column] * q_value
                for value, q_value in zip(vector, q_columns[previous], strict=True)
            ]
        norm_squared = _dot(vector, vector)
        if norm_squared <= 0:
            raise CandidateParseError("matrix is rank deficient")
        r_matrix[column][column] = _sqrt(norm_squared)
        q_columns.append([value / r_matrix[column][column] for value in vector])
    q_matrix = [[q_columns[column][row] for column in range(size)] for row in range(size)]
    return q_matrix, r_matrix


@register_verifier
class QRCholeskyVerifier(L3SpecVerifierBase):
    verifier_id = "msc15_qr_cholesky_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "qr_cholesky":
            raise CandidateParseError("unexpected task_type for decomposition verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        spd = _matrix(inputs.get("spd"), label="spd")
        qr_input = _matrix(inputs.get("qr_input"), label="qr_input")
        if len(spd) != len(qr_input):
            raise CandidateParseError("matrix sizes must match")
        if any(
            spd[row][column] != spd[column][row]
            for row in range(len(spd))
            for column in range(len(spd))
        ):
            raise CandidateParseError("Cholesky input must be symmetric")
        lower = _cholesky(spd)
        q_matrix, r_matrix = _qr(qr_input)
        answer = {
            "cholesky": _matrix_to_strings(lower),
            "Q": _matrix_to_strings(q_matrix),
            "R": _matrix_to_strings(r_matrix),
        }
        steps = (
            step_text("cholesky", value=answer["cholesky"]),
            step_text("qr_Q", value=answer["Q"]),
            step_text("qr_R", value=answer["R"]),
        )
        return answer, steps


def _two_by_two_congruence(
    matrix: list[list[Fraction]],
    first: int,
    second: int,
) -> None:
    """Apply T^T*A*T in place with T = [[1, 1], [1, -1]] on two coordinates."""
    size = len(matrix)
    transform = [[Fraction(int(row == column)) for column in range(size)] for row in range(size)]
    transform[first][first] = Fraction(1)
    transform[first][second] = Fraction(1)
    transform[second][first] = Fraction(1)
    transform[second][second] = Fraction(-1)
    left = [
        [
            sum(
                (transform[inner][row] * matrix[inner][column] for inner in range(size)),
                Fraction(0),
            )
            for column in range(size)
        ]
        for row in range(size)
    ]
    for row in range(size):
        for column in range(size):
            matrix[row][column] = sum(
                (left[row][inner] * transform[inner][column] for inner in range(size)),
                Fraction(0),
            )


def _ldl_diagonal(matrix: list[list[Fraction]]) -> list[Fraction]:
    """Exact diagonal of a symmetric matrix under congruence.

    This is symmetric Gaussian elimination (an LDL^T diagonal when the usual
    pivots are nonzero).  Symmetric row/column swaps handle zero diagonal
    pivots; if the remaining diagonal is entirely zero, a two-coordinate
    congruence produces a nonzero pair of pivots without leaving the rationals.
    Sylvester's law of inertia makes the signs of the returned diagonal exact.
    """
    size = len(matrix)
    work = [row[:] for row in matrix]
    diagonal: list[Fraction] = []
    for index in range(size):
        pivot_index = next(
            (row for row in range(index, size) if work[row][row] != 0),
            None,
        )
        if pivot_index is None:
            partner = next(
                (column for column in range(index + 1, size) if work[index][column] != 0),
                None,
            )
            if partner is None:
                diagonal.append(Fraction(0))
                continue
            _two_by_two_congruence(work, index, partner)
        elif pivot_index != index:
            work[index], work[pivot_index] = work[pivot_index], work[index]
            for row in range(size):
                work[row][index], work[row][pivot_index] = (
                    work[row][pivot_index],
                    work[row][index],
                )
        pivot = work[index][index]
        diagonal.append(pivot)
        for row in range(index + 1, size):
            factor = work[row][index] / pivot
            for column in range(index + 1, size):
                work[row][column] -= factor * work[index][column]
        for row in range(index + 1, size):
            work[row][index] = Fraction(0)
            work[index][row] = Fraction(0)
    return diagonal


def _spectral_inertia(matrix: list[list[Fraction]]) -> tuple[int, int, int]:
    sympy_matrix = sp.Matrix(
        [[sp.Rational(value.numerator, value.denominator) for value in row] for row in matrix]
    )
    roots = sp.polys.polytools.real_roots(sympy_matrix.charpoly().as_expr())
    positive = sum(1 for root in roots if sp.sign(root) > 0)
    negative = sum(1 for root in roots if sp.sign(root) < 0)
    zero = len(roots) - positive - negative
    return positive, negative, zero


@register_verifier
class QuadraticFormSignatureVerifier(L3SpecVerifierBase):
    verifier_id = "msc15_quadratic_form_signature_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "quadratic_form_signature":
            raise CandidateParseError("unexpected task_type for quadratic verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        matrix = _matrix(inputs.get("matrix"), label="matrix")
        if any(
            matrix[row][column] != matrix[column][row]
            for row in range(len(matrix))
            for column in range(len(matrix))
        ):
            raise CandidateParseError("quadratic form matrix must be symmetric")
        diagonal = _ldl_diagonal(matrix)
        positive, negative, zero = _spectral_inertia(matrix)
        diagonal_signs = (
            sum(1 for value in diagonal if value > 0),
            sum(1 for value in diagonal if value < 0),
            sum(1 for value in diagonal if value == 0),
        )
        if diagonal_signs != (positive, negative, zero):
            raise CandidateParseError("congruence diagonal has incorrect inertia")
        if positive == 0 and negative == 0:
            definiteness = "zero"
        elif negative == 0 and zero == 0:
            definiteness = "positive_definite"
        elif positive == 0 and zero == 0:
            definiteness = "negative_definite"
        elif negative == 0:
            definiteness = "positive_semidefinite"
        elif positive == 0:
            definiteness = "negative_semidefinite"
        else:
            definiteness = "indefinite"
        answer = {
            "ldl_diagonal": [fraction_text(value) for value in diagonal],
            "inertia": [positive, negative, zero],
            "signature": positive - negative,
            "definiteness": definiteness,
        }
        steps = (
            step_text(
                "ldl_diagonal",
                value=[fraction_text(value) for value in diagonal],
            ),
            step_text(
                "inertia",
                value={"positive": positive, "negative": negative, "zero": zero},
            ),
            step_text("definiteness", value=definiteness),
        )
        return answer, steps
