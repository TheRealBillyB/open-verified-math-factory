from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_MAX_COEFFICIENT = 10_000
_MAX_ENDPOINT = 10_000
_MAX_WIDTH = 1_000
_MAX_BLOCK_PARAMETER = 64


def _polynomial_value(coefficients: Sequence[int], point: Fraction) -> Fraction:
    value = Fraction(0)
    for coefficient in reversed(coefficients):
        value = value * point + coefficient
    return value


def _vector_text(vector: Sequence[Fraction]) -> list[str]:
    return [fraction_text(value) for value in vector]


def _matrix_text(matrix: Sequence[Sequence[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _identity(size: int) -> list[list[Fraction]]:
    return [[Fraction(int(row == column)) for column in range(size)] for row in range(size)]


def _multiply(
    left: Sequence[Sequence[Fraction]],
    right: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    size = len(left)
    return [
        [
            sum(
                (left[row][inner] * right[inner][column] for inner in range(size)),
                Fraction(0),
            )
            for column in range(size)
        ]
        for row in range(size)
    ]


def _characteristic_polynomial(matrix: Sequence[Sequence[Fraction]]) -> list[Fraction]:
    size = len(matrix)
    transform = _identity(size)
    coefficients = [Fraction(1)]
    for order in range(1, size + 1):
        product = _multiply(matrix, transform)
        coefficient = (
            -sum(
                (product[index][index] for index in range(size)),
                Fraction(0),
            )
            / order
        )
        coefficients.append(coefficient)
        transform = [
            [
                product[row][column] + (coefficient if row == column else Fraction(0))
                for column in range(size)
            ]
            for row in range(size)
        ]
    return coefficients


def _primitive_integer_polynomial(coefficients: Sequence[Fraction]) -> list[int]:
    scale = 1
    for coefficient in coefficients:
        scale = math.lcm(scale, coefficient.denominator)
    integer_coefficients = [
        coefficient.numerator * (scale // coefficient.denominator) for coefficient in coefficients
    ]
    common = 0
    for coefficient in integer_coefficients:
        common = math.gcd(common, abs(coefficient))
    if common > 1:
        integer_coefficients = [coefficient // common for coefficient in integer_coefficients]
    if integer_coefficients[0] < 0:
        integer_coefficients = [-coefficient for coefficient in integer_coefficients]
    return integer_coefficients


def _divisors(value: int) -> list[int]:
    found: set[int] = set()
    for candidate in range(1, math.isqrt(value) + 1):
        if value % candidate == 0:
            found.add(candidate)
            found.add(value // candidate)
    return sorted(found)


def _evaluate_integer_polynomial(coefficients: Sequence[int], point: Fraction) -> Fraction:
    value = Fraction(0)
    for coefficient in coefficients:
        value = value * point + coefficient
    return value


def _one_rational_root(coefficients: Sequence[Fraction]) -> Fraction | None:
    if coefficients[-1] == 0:
        return Fraction(0)
    integer_coefficients = _primitive_integer_polynomial(coefficients)
    for numerator in _divisors(abs(integer_coefficients[-1])):
        for denominator in _divisors(abs(integer_coefficients[0])):
            for candidate in (
                Fraction(numerator, denominator),
                Fraction(-numerator, denominator),
            ):
                if _evaluate_integer_polynomial(integer_coefficients, candidate) == 0:
                    return candidate
    return None


def _deflate_polynomial(
    coefficients: Sequence[Fraction],
    root: Fraction,
) -> list[Fraction]:
    quotient = [coefficients[0]]
    for coefficient in coefficients[1:]:
        quotient.append(coefficient + root * quotient[-1])
    remainder = quotient.pop()
    if remainder != 0:
        raise CandidateParseError("characteristic polynomial root is inconsistent")
    return quotient


def _rational_roots(coefficients: Sequence[Fraction]) -> list[Fraction]:
    roots: list[Fraction] = []
    current = list(coefficients)
    while len(current) > 1:
        if len(current) == 2:
            roots.append(-current[1] / current[0])
            break
        root = _one_rational_root(current)
        if root is None:
            raise CandidateParseError(
                "iteration matrix characteristic polynomial has irrational roots"
            )
        roots.append(root)
        current = _deflate_polynomial(current, root)
    return roots


def _spectral_radius(matrix: Sequence[Sequence[Fraction]]) -> Fraction:
    roots = _rational_roots(_characteristic_polynomial(matrix))
    if not roots:
        raise CandidateParseError("cannot compute a spectral radius")
    return max(abs(root) for root in roots)


def _block_spectral_radius(matrix: Sequence[Sequence[Fraction]]) -> Fraction:
    """Spectral radius from independent 2x2 diagonal blocks.

    Constructed iteration matrices are block diagonal. Checking that structure
    avoids expanding a large degree-6 polynomial and keeps malformed-input work
    bounded by the small block characteristic polynomials.
    """
    size = len(matrix)
    if size % 2:
        raise CandidateParseError("iteration matrix must have 2x2 blocks")
    for row in range(size):
        for column in range(size):
            if row // 2 != column // 2 and matrix[row][column] != 0:
                raise CandidateParseError("iteration matrix is not block diagonal")
    radius = Fraction(0)
    for start in range(0, size, 2):
        block = [
            [matrix[start][start], matrix[start][start + 1]],
            [matrix[start + 1][start], matrix[start + 1][start + 1]],
        ]
        block_radius = _spectral_radius(block)
        radius = max(radius, block_radius)
    return radius


def _frobenius_squared(matrix: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(
        (value * value for row in matrix for value in row),
        Fraction(0),
    )


def _gauss_seidel_iteration_matrix(
    matrix: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    size = len(matrix)
    lower = [
        [matrix[row][column] if row >= column else Fraction(0) for column in range(size)]
        for row in range(size)
    ]
    upper = [
        [-matrix[row][column] if row < column else Fraction(0) for column in range(size)]
        for row in range(size)
    ]
    inverse = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for row in range(size):
        diagonal = lower[row][row]
        if diagonal == 0:
            raise CandidateParseError("Gauss-Seidel diagonal is zero")
        inverse[row][row] = 1 / diagonal
        for column in range(row):
            inverse[row][column] = (
                -sum(
                    (lower[row][inner] * inverse[inner][column] for inner in range(column, row)),
                    Fraction(0),
                )
                / diagonal
            )
    return _multiply(inverse, upper)


def _jacobi_iterates(
    matrix: Sequence[Sequence[Fraction]],
    scaling: Sequence[Fraction],
    rhs: Sequence[int],
    initial: Sequence[int],
    iterations: int,
) -> list[list[Fraction]]:
    size = len(matrix)
    current = [Fraction(value) for value in initial]
    iterates: list[list[Fraction]] = []
    for _ in range(iterations):
        updated: list[Fraction] = []
        for row in range(size):
            residual = Fraction(rhs[row]) - sum(
                (matrix[row][column] * current[column] for column in range(size)),
                Fraction(0),
            )
            updated.append(current[row] + residual / scaling[row])
        current = updated
        iterates.append(list(current))
    return iterates


def _gauss_seidel_iterates(
    matrix: Sequence[Sequence[Fraction]],
    rhs: Sequence[int],
    initial: Sequence[int],
    iterations: int,
) -> list[list[Fraction]]:
    size = len(matrix)
    current = [Fraction(value) for value in initial]
    iterates: list[list[Fraction]] = []
    for _ in range(iterations):
        updated = list(current)
        for row in range(size):
            lower_sum = sum(
                (matrix[row][column] * updated[column] for column in range(row)),
                Fraction(0),
            )
            upper_sum = sum(
                (matrix[row][column] * current[column] for column in range(row + 1, size)),
                Fraction(0),
            )
            updated[row] = (Fraction(rhs[row]) - lower_sum - upper_sum) / matrix[row][row]
        current = updated
        iterates.append(list(current))
    return iterates


@register_verifier
class QuadratureErrorVerifier(L3SpecVerifierBase):
    verifier_id = "msc65_quadrature_error_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "quadrature_error":
            raise CandidateParseError("unexpected task_type for quadrature verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        coefficients = inputs.get("coefficients")
        left = inputs.get("a")
        right = inputs.get("b")
        subintervals = inputs.get("n")
        if (
            not isinstance(coefficients, list)
            or not 2 <= len(coefficients) <= 9
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or abs(value) > _MAX_COEFFICIENT
                for value in coefficients
            )
            or coefficients[-1] == 0
            or isinstance(left, bool)
            or not isinstance(left, int)
            or abs(left) > _MAX_ENDPOINT
            or isinstance(right, bool)
            or not isinstance(right, int)
            or abs(right) > _MAX_ENDPOINT
            or not 1 <= right - left <= _MAX_WIDTH
            or isinstance(subintervals, bool)
            or not isinstance(subintervals, int)
            or not 2 <= subintervals <= 10
            or subintervals % 2 != 0
        ):
            raise CandidateParseError("invalid composite quadrature inputs")
        step = Fraction(right - left, subintervals)
        nodes = [left + index * step for index in range(subintervals + 1)]
        values = [_polynomial_value(coefficients, node) for node in nodes]
        trapezoid = step * ((values[0] + values[-1]) / 2 + sum(values[1:-1], Fraction(0)))
        simpson = (
            step
            * (
                values[0]
                + values[-1]
                + 4 * sum(values[1:-1:2], Fraction(0))
                + 2 * sum(values[2:-1:2], Fraction(0))
            )
            / 3
        )
        true_integral = sum(
            (
                Fraction(coefficient, power + 1)
                * (Fraction(right) ** (power + 1) - Fraction(left) ** (power + 1))
                for power, coefficient in enumerate(coefficients)
            ),
            Fraction(0),
        )
        trapezoid_error = trapezoid - true_integral
        simpson_error = simpson - true_integral
        answer = {
            "trapezoid": fraction_text(trapezoid),
            "simpson": fraction_text(simpson),
            "true_integral": fraction_text(true_integral),
            "trapezoid_error": fraction_text(trapezoid_error),
            "simpson_error": fraction_text(simpson_error),
            "nodes": _vector_text(nodes),
        }
        steps = (
            step_text(
                "integrand_values",
                nodes=_vector_text(nodes),
                values=_vector_text(values),
            ),
            step_text("trapezoid_sum", value=fraction_text(trapezoid)),
            step_text("simpson_sum", value=fraction_text(simpson)),
            step_text("true_integral", value=fraction_text(true_integral)),
            step_text(
                "errors",
                trapezoid_error=fraction_text(trapezoid_error),
                simpson_error=fraction_text(simpson_error),
            ),
        )
        return answer, steps


def _bounded_fraction(value: object, *, label: str) -> Fraction:
    parsed = fraction_value(value, label=label)
    if parsed.denominator > _MAX_BLOCK_PARAMETER or abs(parsed.numerator) > _MAX_BLOCK_PARAMETER:
        raise CandidateParseError(f"{label} is outside the supported range")
    return parsed


def _fraction_list(
    value: object,
    *,
    label: str,
    minimum_length: int,
    maximum_length: int,
) -> list[Fraction]:
    if not isinstance(value, list) or not minimum_length <= len(value) <= maximum_length:
        raise CandidateParseError(f"invalid {label} list")
    return [_bounded_fraction(item, label=label) for item in value]


def _integer_vector(
    value: object,
    *,
    label: str,
    length: int,
) -> list[int]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(
            isinstance(item, bool) or not isinstance(item, int) or abs(item) > _MAX_ENDPOINT
            for item in value
        )
    ):
        raise CandidateParseError(f"invalid {label} vector")
    return list(value)


@register_verifier
class IterativeLinearSolverVerifier(L3SpecVerifierBase):
    verifier_id = "msc65_iterative_linear_solver_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "iterative_linear_solver":
            raise CandidateParseError("unexpected task_type for iterative solver")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        u_values = _fraction_list(
            inputs.get("u"),
            label="u",
            minimum_length=1,
            maximum_length=3,
        )
        v_values = _fraction_list(
            inputs.get("v"),
            label="v",
            minimum_length=1,
            maximum_length=3,
        )
        if len(u_values) != len(v_values):
            raise CandidateParseError("u and v block lists must have equal length")
        for u_value, v_value in zip(u_values, v_values, strict=True):
            if abs(u_value) + abs(v_value) >= 1:
                raise CandidateParseError("block parameters violate diagonal dominance")
            if u_value * u_value + v_value * v_value >= 1:
                raise CandidateParseError("Jacobi block spectral radius is not below one")
        block_count = len(u_values)
        size = 2 * block_count
        scaling = _fraction_list(
            inputs.get("diagonal"),
            label="diagonal",
            minimum_length=size,
            maximum_length=size,
        )
        if any(value <= 0 for value in scaling):
            raise CandidateParseError("diagonal scaling must be positive")
        rhs = _integer_vector(inputs.get("b"), label="b", length=size)
        initial = _integer_vector(inputs.get("x0"), label="x0", length=size)
        iterations = inputs.get("iterations")
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, int)
            or not 1 <= iterations <= 5
        ):
            raise CandidateParseError("iterations is outside the supported range")
        jacobi_block_matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
        for block, (u_value, v_value) in enumerate(zip(u_values, v_values, strict=True)):
            row = 2 * block
            jacobi_block_matrix[row][row] = u_value
            jacobi_block_matrix[row][row + 1] = v_value
            jacobi_block_matrix[row + 1][row] = v_value
            jacobi_block_matrix[row + 1][row + 1] = -u_value
        matrix = [
            [
                scaling[row]
                * (
                    (Fraction(1) if row == column else Fraction(0))
                    - jacobi_block_matrix[row][column]
                )
                for column in range(size)
            ]
            for row in range(size)
        ]
        for row in range(size):
            diagonal_magnitude = abs(matrix[row][row])
            off_diagonal = sum(
                (abs(matrix[row][column]) for column in range(size) if column != row),
                Fraction(0),
            )
            if diagonal_magnitude <= off_diagonal:
                raise CandidateParseError("matrix is not strictly diagonally dominant")
        jacobi_matrix = [
            [
                ((scaling[row] if row == column else Fraction(0)) - matrix[row][column])
                / scaling[row]
                for column in range(size)
            ]
            for row in range(size)
        ]
        gauss_seidel_matrix = _gauss_seidel_iteration_matrix(matrix)
        jacobi_iterates = _jacobi_iterates(matrix, scaling, rhs, initial, iterations)
        gauss_seidel_iterates = _gauss_seidel_iterates(
            matrix,
            rhs,
            initial,
            iterations,
        )
        jacobi_radius = _block_spectral_radius(jacobi_matrix)
        gauss_seidel_radius = _block_spectral_radius(gauss_seidel_matrix)
        if jacobi_radius >= 1 or gauss_seidel_radius >= 1:
            raise CandidateParseError("iteration matrix spectral radius is not below one")
        jacobi_frobenius = _frobenius_squared(jacobi_matrix)
        gauss_seidel_frobenius = _frobenius_squared(gauss_seidel_matrix)
        answer = {
            "jacobi_iterates": [_vector_text(vector) for vector in jacobi_iterates],
            "gauss_seidel_iterates": [_vector_text(vector) for vector in gauss_seidel_iterates],
            "jacobi_spectral_radius": fraction_text(jacobi_radius),
            "gauss_seidel_spectral_radius": fraction_text(gauss_seidel_radius),
            "jacobi_frobenius_squared": fraction_text(jacobi_frobenius),
            "gauss_seidel_frobenius_squared": fraction_text(gauss_seidel_frobenius),
        }
        steps = (
            step_text("jacobi_matrix", value=_matrix_text(jacobi_matrix)),
            step_text(
                "gauss_seidel_matrix",
                value=_matrix_text(gauss_seidel_matrix),
            ),
            step_text(
                "iterates",
                jacobi=[_vector_text(vector) for vector in jacobi_iterates],
                gauss_seidel=[_vector_text(vector) for vector in gauss_seidel_iterates],
            ),
            step_text(
                "spectral_radii",
                jacobi=fraction_text(jacobi_radius),
                gauss_seidel=fraction_text(gauss_seidel_radius),
            ),
            step_text(
                "frobenius_squared",
                jacobi=fraction_text(jacobi_frobenius),
                gauss_seidel=fraction_text(gauss_seidel_frobenius),
            ),
        )
        return answer, steps
