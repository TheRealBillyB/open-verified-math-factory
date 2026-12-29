from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


def _random_fraction(rng: random.Random, bound: int) -> Fraction:
    return Fraction(rng.randint(-bound, bound), rng.randint(1, bound))


def _matrix_to_strings(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _lu_fraction(
    matrix: list[list[Fraction]],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    size = len(matrix)
    lower = [[Fraction(int(row == column)) for column in range(size)] for row in range(size)]
    upper = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for column in range(size):
        for row in range(column, size):
            upper[column][row] = matrix[row][column] - sum(
                (lower[column][k] * upper[k][row] for k in range(column)),
                Fraction(0),
            )
        if upper[column][column] == 0:
            raise ValueError("zero pivot")
        for row in range(column + 1, size):
            lower[row][column] = (
                matrix[row][column]
                - sum(
                    (lower[row][k] * upper[k][column] for k in range(column)),
                    Fraction(0),
                )
            ) / upper[column][column]
    return lower, upper


@register_generator
class MatrixInverseAdjugateGenerator(L3SpecGenerator):
    generator_id = "msc15_matrix_inverse_adjugate_v1"
    verifier_id = "msc15_matrix_inverse_adjugate_verifier_v1"
    msc_codes = ("15A09",)
    msc_primary = "15"
    branch_name = "linear_algebra_inverse_adjugate"
    framing_type = "symbolic"
    structure_family = "msc15_matrix_inverse_adjugate_family"
    seed_scope = "msc15_matrix_inverse_adjugate_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 4
        bound = 2 + 2 * difficulty
        while True:
            matrix = [[rng.randint(-bound, bound) for _ in range(size)] for _ in range(size)]
            sympy_matrix = sp.Matrix(matrix)
            determinant = int(sympy_matrix.det())
            if determinant:
                break
        adjugate = sympy_matrix.adjugate()
        inverse = sympy_matrix.inv()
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
        spec = {
            "spec_version": 1,
            "task_type": "matrix_inverse_adjugate",
            "inputs": {"matrix": matrix},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["determinant", "adjugate", "inverse"],
            },
        }
        answer = json_answer(
            {
                "determinant": determinant,
                "adjugate": adjugate_values,
                "inverse": inverse_values,
            }
        )
        steps = (
            step_text("determinant", value=determinant),
            step_text("adjugate", value=adjugate_values),
            step_text("inverse", value=inverse_values),
        )
        structure_key = f"matrix_inverse_adjugate:A={tuple(tuple(row) for row in matrix)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        return (
            f"For the integer matrix A = {matrix}, compute det(A), the "
            "adjugate matrix adj(A) satisfying A*adj(A) = det(A)*I, and the "
            "inverse A^-1 = adj(A)/det(A). Return a JSON object with keys "
            "determinant (integer), adjugate (integer row-major matrix), and "
            "inverse (row-major matrix of exact rational strings)."
        )


@register_generator
class MatrixInverseAdjWordGenerator(MatrixInverseAdjugateGenerator):
    generator_id = "msc15_matrix_inverse_adjugate_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        return (
            "A rational-matrix problem uses "
            f"A = {matrix}. Find det(A), the adjugate, and the inverse. "
            "Return JSON with keys determinant, adjugate (integer row-major "
            "matrix), and inverse (row-major exact rational strings)."
        )


@register_generator
class DeterminantLUGenerator(L3SpecGenerator):
    generator_id = "msc15_determinant_lu_v1"
    verifier_id = "msc15_determinant_lu_verifier_v1"
    msc_codes = ("15A15",)
    msc_primary = "15"
    branch_name = "linear_algebra_determinant_lu"
    framing_type = "symbolic"
    structure_family = "msc15_determinant_lu_family"
    seed_scope = "msc15_determinant_lu_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 3
        bound = 2 + 2 * difficulty
        while True:
            matrix = [[rng.randint(-bound, bound) for _ in range(size)] for _ in range(size)]
            try:
                lower, upper = _lu_fraction([[Fraction(value) for value in row] for row in matrix])
                break
            except ValueError:
                continue
        determinant = Fraction(1)
        for index in range(size):
            determinant *= upper[index][index]
        lower_text = _matrix_to_strings(lower)
        upper_text = _matrix_to_strings(upper)
        spec = {
            "spec_version": 1,
            "task_type": "determinant_lu",
            "inputs": {"matrix": matrix},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["determinant", "L", "U"],
            },
        }
        answer = json_answer(
            {
                "determinant": fraction_text(determinant),
                "L": lower_text,
                "U": upper_text,
            }
        )
        steps = (
            step_text("lu_lower", value=lower_text),
            step_text("lu_upper", value=upper_text),
            step_text("determinant", value=fraction_text(determinant)),
        )
        structure_key = f"determinant_lu:A={tuple(tuple(row) for row in matrix)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        return (
            f"For A = {matrix}, compute the Doolittle LU factorization "
            "A = L*U with no row swaps, where L is unit lower triangular and "
            "U is upper triangular, and compute det(A) as the product of the "
            "diagonal entries of U. Return a JSON object with keys "
            "determinant, L, and U, all row-major exact rational strings."
        )


@register_generator
class DeterminantLUWordProblemGenerator(DeterminantLUGenerator):
    generator_id = "msc15_determinant_lu_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        return (
            "A matrix factorization problem uses "
            f"A = {matrix}. Find the no-pivot Doolittle decomposition A = L*U "
            "with unit lower-triangular L and upper-triangular U, and find "
            "det(A). Return JSON with keys determinant, L, and U, using exact "
            "rational strings in row-major order."
        )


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


def _block_rotation(
    rng: random.Random,
    size: int,
) -> list[list[Fraction]]:
    triples = ((3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25))
    blocks = []
    remaining = size
    while remaining >= 2:
        a, b, c = rng.choice(triples)
        if rng.getrandbits(1):
            a, b = b, a
        if rng.getrandbits(1):
            b = -b
        blocks.append(
            [
                [Fraction(a, c), Fraction(-b, c)],
                [Fraction(b, c), Fraction(a, c)],
            ]
        )
        remaining -= 2
    if remaining:
        blocks.append([[Fraction(1)]])
    matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    offset = 0
    for block in blocks:
        for row in range(len(block)):
            for column in range(len(block)):
                matrix[offset + row][offset + column] = block[row][column]
        offset += len(block)
    return matrix


@register_generator
class QRCholeskyGenerator(L3SpecGenerator):
    generator_id = "msc15_qr_cholesky_v1"
    verifier_id = "msc15_qr_cholesky_verifier_v1"
    msc_codes = ("15A23",)
    msc_primary = "15"
    branch_name = "linear_algebra_decompositions"
    framing_type = "symbolic"
    structure_family = "msc15_qr_cholesky_family"
    seed_scope = "msc15_qr_cholesky_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 4
        bound = 2 + 2 * difficulty
        lower = [[Fraction(0) for _ in range(size)] for _ in range(size)]
        for row in range(size):
            for column in range(row + 1):
                if row == column:
                    lower[row][column] = Fraction(rng.randint(1, bound))
                else:
                    lower[row][column] = Fraction(rng.randint(-bound, bound))
        spd = _matmul_fraction(lower, [list(row) for row in zip(*lower, strict=False)])
        q_matrix = _block_rotation(rng, size)
        r_matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
        for row in range(size):
            for column in range(row, size):
                if row == column:
                    r_matrix[row][column] = Fraction(rng.randint(1, bound))
                else:
                    r_matrix[row][column] = Fraction(rng.randint(-bound, bound))
        qr_input = _matmul_fraction(q_matrix, r_matrix)
        answer = {
            "cholesky": _matrix_to_strings(lower),
            "Q": _matrix_to_strings(q_matrix),
            "R": _matrix_to_strings(r_matrix),
        }
        spec = {
            "spec_version": 1,
            "task_type": "qr_cholesky",
            "inputs": {
                "spd": _matrix_to_strings(spd),
                "qr_input": _matrix_to_strings(qr_input),
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["cholesky", "Q", "R"],
            },
        }
        answer_text = json_answer(answer)
        steps = (
            step_text("cholesky", value=answer["cholesky"]),
            step_text("qr_Q", value=answer["Q"]),
            step_text("qr_R", value=answer["R"]),
        )
        structure_key = (
            f"qr_cholesky:spd={tuple(tuple(row) for row in spd)}"
            f":qr={tuple(tuple(row) for row in qr_input)}"
        )
        return spec, answer_text, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Two exact matrix decompositions are requested. For the "
            f"symmetric positive-definite matrix {values['spd']}, find the "
            "lower-triangular Cholesky factor L with positive diagonal such "
            "that A = L*L^T. For B = "
            f"{values['qr_input']}, find the QR factorization B = Q*R where "
            "Q has orthonormal columns and R is upper triangular with "
            "positive diagonal. Return a JSON object with keys cholesky, Q, "
            "and R, each a row-major matrix of exact rational strings."
        )


@register_generator
class QRCholeskyWordProblemGenerator(QRCholeskyGenerator):
    generator_id = "msc15_qr_cholesky_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "An exact decomposition problem gives symmetric "
            f"positive-definite A = {values['spd']} and B = {values['qr_input']}. "
            "Compute the positive-diagonal Cholesky factor of A and the QR "
            "factorization of B with positive diagonal R. Return JSON with "
            "keys cholesky, Q, and R as row-major exact rational matrices."
        )


def _ldl_diagonal(matrix: list[list[Fraction]]) -> list[Fraction]:
    size = len(matrix)
    sympy_matrix = sp.Matrix(
        [[sp.Rational(value.numerator, value.denominator) for value in row] for row in matrix]
    )
    for order in range(1, size + 1):
        if sympy_matrix[:order, :order].det() == 0:
            raise ValueError("leading principal minor is zero")
    _, diagonal = sympy_matrix.LDLdecomposition(hermitian=False)
    return [
        Fraction(int(diagonal[index, index].p), int(diagonal[index, index].q))
        for index in range(size)
    ]


@register_generator
class QuadraticFormSignatureGenerator(L3SpecGenerator):
    generator_id = "msc15_quadratic_form_signature_v1"
    verifier_id = "msc15_quadratic_form_signature_verifier_v1"
    msc_codes = ("15A63",)
    msc_primary = "15"
    branch_name = "linear_algebra_quadratic_forms"
    framing_type = "symbolic"
    structure_family = "msc15_quadratic_form_signature_family"
    seed_scope = "msc15_quadratic_form_signature_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 4
        bound = 5 + 2 * difficulty
        while True:
            matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
            for row in range(size):
                for column in range(row, size):
                    value = _random_fraction(rng, bound)
                    matrix[row][column] = value
                    matrix[column][row] = value
            try:
                diagonal = _ldl_diagonal(matrix)
                break
            except (ValueError, ZeroDivisionError):
                continue
        positive = sum(1 for value in diagonal if value > 0)
        negative = sum(1 for value in diagonal if value < 0)
        zero = size - positive - negative
        if negative == 0 and zero == 0:
            definiteness = "positive_definite"
        elif positive == 0 and zero == 0:
            definiteness = "negative_definite"
        elif negative == 0:
            definiteness = "positive_semidefinite"
        elif positive == 0:
            definiteness = "negative_semidefinite"
        else:
            definiteness = "indefinite"
        matrix_text = _matrix_to_strings(matrix)
        answer = {
            "ldl_diagonal": [fraction_text(value) for value in diagonal],
            "inertia": [positive, negative, zero],
            "signature": positive - negative,
            "definiteness": definiteness,
        }
        spec = {
            "spec_version": 1,
            "task_type": "quadratic_form_signature",
            "inputs": {"matrix": matrix_text},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "ldl_diagonal",
                    "inertia",
                    "signature",
                    "definiteness",
                ],
            },
        }
        answer_text = json_answer(answer)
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
        structure_key = f"quadratic_form_signature:A={tuple(tuple(row) for row in matrix_text)}"
        return spec, answer_text, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        return (
            f"For the symmetric rational matrix A = {matrix}, use an exact "
            "LDL^T decomposition with unit lower-triangular L and diagonal D "
            "to find the Sylvester inertia (n_+,n_-,n_0), the signature "
            "n_+-n_-, and the definiteness class. Return a JSON object with "
            "keys ldl_diagonal (the diagonal of D in order), inertia (a "
            "three-element list), signature (integer), and definiteness "
            "(positive_definite, negative_definite, positive_semidefinite, "
            "negative_semidefinite, indefinite, or zero)."
        )


@register_generator
class QuadraticFormSignatureWordProblemGenerator(QuadraticFormSignatureGenerator):
    generator_id = "msc15_quadratic_form_signature_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        return (
            "A quadratic-form problem uses the symmetric matrix "
            f"A = {matrix}. Compute its exact LDL^T diagonal, Sylvester "
            "inertia, signature, and definiteness. Return JSON with keys "
            "ldl_diagonal, inertia=[n_+,n_-,n_0], signature, and "
            "definiteness using the standard classification names."
        )
