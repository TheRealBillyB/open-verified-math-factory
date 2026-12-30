from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from functools import lru_cache
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_MAX_LINEAR_MATRIX_ENTRY = 10_000
_MAX_INEQUALITY_ITEMS = 16
_MAX_INEQUALITY_WEIGHT = 10_000
_MAX_INEQUALITY_VECTOR_ENTRY = 10_000
_MAX_RATIONAL_PART = 1_000_000
_MAX_TRIPLE_ENTRY = 1_000
_MAX_NORMAL_ENTRY = 256
_MAX_POINT_COUNT = 32
_MAX_POINT_COORDINATE = 10_000
_INEQUALITY_POLYNOMIALS = ("square", "fourth")


def _require_inputs(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    spec_version = spec.get("spec_version")
    if isinstance(spec_version, bool) or spec_version != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


def _bounded_integer(
    value: object,
    *,
    minimum: int,
    maximum: int,
    label: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum},{maximum}]")
    return value


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


@lru_cache(maxsize=64)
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


def _identity_mod(size: int) -> list[list[int]]:
    return [[1 if row == column else 0 for column in range(size)] for row in range(size)]


def _matrix_product_mod(
    left: Sequence[Sequence[int]],
    right: Sequence[Sequence[int]],
    prime: int,
) -> list[list[int]]:
    size = len(left)
    return [
        [
            sum(left[row][inner] * right[inner][column] for inner in range(size)) % prime
            for column in range(size)
        ]
        for row in range(size)
    ]


def _matrix_power_mod(
    matrix: Sequence[Sequence[int]],
    exponent: int,
    prime: int,
) -> list[list[int]]:
    size = len(matrix)
    result = _identity_mod(size)
    base = [[entry % prime for entry in row] for row in matrix]
    remaining = exponent
    while remaining:
        if remaining & 1:
            result = _matrix_product_mod(result, base, prime)
        base = _matrix_product_mod(base, base, prime)
        remaining >>= 1
    return result


def _determinant_mod(
    matrix: Sequence[Sequence[int]],
    prime: int,
) -> int:
    size = len(matrix)
    if size == 2:
        determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    else:
        determinant = (
            matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
            - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
            + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
        )
    return determinant % prime


def _inverse_mod(
    matrix: Sequence[Sequence[int]],
    prime: int,
) -> list[list[int]] | None:
    size = len(matrix)
    augmented = [
        [entry % prime for entry in matrix[row]]
        + [1 if row == column else 0 for column in range(size)]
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
        pivot_inverse = pow(augmented[column][column], prime - 2, prime)
        augmented[column] = [(entry * pivot_inverse) % prime for entry in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    (entry - factor * pivot_entry) % prime
                    for entry, pivot_entry in zip(
                        augmented[row],
                        augmented[column],
                        strict=True,
                    )
                ]
    return [row[size:] for row in augmented]


def _linear_group_order(size: int, prime: int) -> int:
    return math.prod(prime**size - prime**index for index in range(size))


def _verified_multiplicative_order(
    matrix: Sequence[Sequence[int]],
    prime: int,
    group_order: int,
) -> int | None:
    if _determinant_mod(matrix, prime) == 0:
        return None
    order = group_order
    identity = _identity_mod(len(matrix))
    for prime_factor in _prime_factors(group_order):
        while order % prime_factor == 0:
            candidate = order // prime_factor
            if _matrix_power_mod(matrix, candidate, prime) != identity:
                break
            order = candidate
    if order < 1 or group_order % order:
        raise CandidateParseError("multiplicative order does not divide the group order")
    if _matrix_power_mod(matrix, order, prime) != identity:
        raise CandidateParseError("multiplicative order does not reduce to identity")
    for prime_factor in _prime_factors(order):
        if _matrix_power_mod(matrix, order // prime_factor, prime) == identity:
            raise CandidateParseError("multiplicative order is not minimal")
    return order


class LinearGroupVerifier(L3SpecVerifierBase):
    verifier_id = "msc20_linear_group_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "linear_group")
        size = _bounded_integer(
            inputs.get("n"),
            minimum=2,
            maximum=3,
            label="n",
        )
        prime = _bounded_integer(
            inputs.get("p"),
            minimum=2,
            maximum=11,
            label="p",
        )
        if not _is_prime(prime):
            raise CandidateParseError("p must be prime")
        raw_matrix = inputs.get("A")
        if not isinstance(raw_matrix, list) or len(raw_matrix) != size:
            raise CandidateParseError("A must be an n by n integer matrix")
        matrix: list[list[int]] = []
        for row_index, raw_row in enumerate(raw_matrix):
            if not isinstance(raw_row, list) or len(raw_row) != size:
                raise CandidateParseError("A must be an n by n integer matrix")
            row = [
                _bounded_integer(
                    value,
                    minimum=-_MAX_LINEAR_MATRIX_ENTRY,
                    maximum=_MAX_LINEAR_MATRIX_ENTRY,
                    label=f"A[{row_index}] entry",
                )
                for value in raw_row
            ]
            matrix.append(row)

        gl_order = _linear_group_order(size, prime)
        sl_order = gl_order // (prime - 1)
        determinant = _determinant_mod(matrix, prime)
        inverse = _inverse_mod(matrix, prime)
        if determinant == 0:
            if inverse is not None:
                raise CandidateParseError("singular matrix unexpectedly has an inverse")
        else:
            if inverse is None:
                raise CandidateParseError("nonsingular matrix has no modular inverse")
            identity = _identity_mod(size)
            if _matrix_product_mod(matrix, inverse, prime) != identity:
                raise CandidateParseError("inverse fails A*inverse = I")
            if _matrix_product_mod(inverse, matrix, prime) != identity:
                raise CandidateParseError("inverse fails inverse*A = I")
        order = _verified_multiplicative_order(matrix, prime, gl_order)

        answer = {
            "gl_order": gl_order,
            "sl_order": sl_order,
            "determinant_mod_p": determinant,
            "inverse_mod_p": inverse,
            "multiplicative_order": order,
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
        return answer, steps


def _positive_fraction(value: object, *, label: str) -> Fraction:
    exact = fraction_value(value, label=label)
    if abs(exact.numerator) > _MAX_RATIONAL_PART:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= exact.denominator <= _MAX_RATIONAL_PART:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    if exact <= 0:
        raise CandidateParseError(f"{label} must be positive")
    return exact


def _integer_list(
    value: object,
    *,
    label: str,
    minimum_length: int,
    maximum_length: int,
    entry_bound: int,
) -> list[int]:
    if not isinstance(value, list) or not minimum_length <= len(value) <= maximum_length:
        raise CandidateParseError(f"{label} has an invalid length")
    return [
        _bounded_integer(
            entry,
            minimum=-entry_bound,
            maximum=entry_bound,
            label=f"{label}[{index}]",
        )
        for index, entry in enumerate(value)
    ]


def _convex_power(value: Fraction, polynomial: str) -> Fraction:
    if polynomial == "square":
        return value * value
    return value * value * value * value


class AnalyticInequalityVerifier(L3SpecVerifierBase):
    verifier_id = "msc26_analytic_inequality_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "analytic_inequality")
        raw_x = inputs.get("x")
        raw_weights = inputs.get("weights")
        if not isinstance(raw_x, list) or not 1 <= len(raw_x) <= _MAX_INEQUALITY_ITEMS:
            raise CandidateParseError("x must be a nonempty bounded list")
        if not isinstance(raw_weights, list) or len(raw_weights) != len(raw_x):
            raise CandidateParseError("weights must have the same length as x")
        x_values = [
            _positive_fraction(value, label=f"x[{index}]") for index, value in enumerate(raw_x)
        ]
        weights = [
            _bounded_integer(
                value,
                minimum=1,
                maximum=_MAX_INEQUALITY_WEIGHT,
                label=f"weights[{index}]",
            )
            for index, value in enumerate(raw_weights)
        ]
        u_vector = _integer_list(
            inputs.get("u"),
            label="u",
            minimum_length=1,
            maximum_length=_MAX_INEQUALITY_ITEMS,
            entry_bound=_MAX_INEQUALITY_VECTOR_ENTRY,
        )
        v_vector = _integer_list(
            inputs.get("v"),
            label="v",
            minimum_length=len(u_vector),
            maximum_length=len(u_vector),
            entry_bound=_MAX_INEQUALITY_VECTOR_ENTRY,
        )
        polynomial = inputs.get("polynomial")
        if polynomial not in _INEQUALITY_POLYNOMIALS:
            raise CandidateParseError("polynomial must be 'square' or 'fourth'")

        total_weight = sum(weights)
        arithmetic_mean = (
            sum(
                (weight * value for weight, value in zip(weights, x_values, strict=True)),
                Fraction(0),
            )
            / total_weight
        )
        harmonic_mean = Fraction(total_weight) / sum(
            (Fraction(weight) / value for weight, value in zip(weights, x_values, strict=True)),
            Fraction(0),
        )
        u_square_sum = sum(value * value for value in u_vector)
        v_square_sum = sum(value * value for value in v_vector)
        dot_product = sum(left * right for left, right in zip(u_vector, v_vector, strict=True))
        cauchy_deficit = u_square_sum * v_square_sum - dot_product * dot_product
        jensen_value = (
            sum(
                (
                    weight * _convex_power(value, polynomial)
                    for weight, value in zip(weights, x_values, strict=True)
                ),
                Fraction(0),
            )
            / total_weight
        )
        jensen_at_mean = _convex_power(arithmetic_mean, polynomial)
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
        return answer, steps


def _identity_fraction(size: int) -> list[list[Fraction]]:
    return [[Fraction(1 if row == column else 0) for column in range(size)] for row in range(size)]


def _matrix_product(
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


def _transpose(
    matrix: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    return [list(row) for row in zip(*matrix, strict=True)]


def _determinant(matrix: Sequence[Sequence[Fraction]]) -> Fraction:
    size = len(matrix)
    if size == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def _canonical_direction(vector: Sequence[Fraction]) -> list[Fraction]:
    denominator_lcm = 1
    for value in vector:
        denominator_lcm = math.lcm(denominator_lcm, value.denominator)
    integer_vector = [int(value * denominator_lcm) for value in vector]
    divisor = 0
    for value in integer_vector:
        divisor = math.gcd(divisor, abs(value))
    if divisor > 1:
        integer_vector = [value // divisor for value in integer_vector]
    for value in integer_vector:
        if value:
            if value < 0:
                integer_vector = [-entry for entry in integer_vector]
            break
    return [Fraction(value) for value in integer_vector]


def _nullspace_basis(
    matrix: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    row_count = len(matrix)
    column_count = len(matrix[0])
    reduced = [[Fraction(value) for value in row] for row in matrix]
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
        basis.append(_canonical_direction(vector))
    return basis


def _fixed_space_basis(
    composition: Sequence[Sequence[Fraction]],
) -> list[list[Fraction]]:
    size = len(composition)
    equations = [
        [composition[row][column] - (1 if row == column else 0) for column in range(size)]
        for row in range(size)
    ]
    return _nullspace_basis(equations)


def _transform_point(
    matrix: Sequence[Sequence[Fraction]],
    point: Sequence[int],
) -> list[Fraction]:
    return [
        sum(
            (matrix[row][column] * point[column] for column in range(len(point))),
            Fraction(0),
        )
        for row in range(len(point))
    ]


def _matrix_texts(matrix: Sequence[Sequence[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _vector_texts(vector: Sequence[Fraction]) -> list[str]:
    return [fraction_text(value) for value in vector]


def _reflection_matrices(
    dimension: int,
    triple: Sequence[int],
    normal: Sequence[int],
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
    return rotation, reflection, _matrix_product(reflection, rotation)


def _validate_reflection_matrices(
    rotation: Sequence[Sequence[Fraction]],
    reflection: Sequence[Sequence[Fraction]],
    composition: Sequence[Sequence[Fraction]],
) -> int:
    identity = _identity_fraction(len(rotation))
    if _matrix_product(_transpose(rotation), rotation) != identity:
        raise CandidateParseError("rotation is not orthogonal")
    if _determinant(rotation) != 1:
        raise CandidateParseError("rotation determinant is not one")
    if _transpose(reflection) != [list(row) for row in reflection]:
        raise CandidateParseError("reflection is not symmetric")
    if _matrix_product(reflection, reflection) != identity:
        raise CandidateParseError("reflection is not an involution")
    if _determinant(reflection) != -1:
        raise CandidateParseError("reflection determinant is not minus one")
    if _matrix_product(reflection, rotation) != [list(row) for row in composition]:
        raise CandidateParseError("composition is not H R")
    determinant = _determinant(composition)
    if determinant not in (Fraction(-1), Fraction(1)):
        raise CandidateParseError("composition determinant is not plus or minus one")
    if determinant.denominator != 1:
        raise CandidateParseError("composition determinant is not integral")
    return determinant.numerator


class ReflectionIsometryVerifier(L3SpecVerifierBase):
    verifier_id = "msc51_reflection_isometry_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "reflection_isometry")
        dimension = _bounded_integer(
            inputs.get("dimension"),
            minimum=2,
            maximum=3,
            label="dimension",
        )
        raw_triple = inputs.get("triple")
        triple = _integer_list(
            raw_triple,
            label="triple",
            minimum_length=3,
            maximum_length=3,
            entry_bound=_MAX_TRIPLE_ENTRY,
        )
        leg_a, leg_b, hypotenuse = triple
        if leg_a <= 0 or leg_b <= 0 or hypotenuse <= 0:
            raise CandidateParseError("Pythagorean triple entries must be positive")
        if leg_a * leg_a + leg_b * leg_b != hypotenuse * hypotenuse:
            raise CandidateParseError("triple is not Pythagorean")
        if math.gcd(math.gcd(leg_a, leg_b), hypotenuse) != 1:
            raise CandidateParseError("triple is not primitive")
        normal = _integer_list(
            inputs.get("normal"),
            label="normal",
            minimum_length=dimension,
            maximum_length=dimension,
            entry_bound=_MAX_NORMAL_ENTRY,
        )
        if not any(normal):
            raise CandidateParseError("normal must be nonzero")
        raw_points = inputs.get("points")
        if not isinstance(raw_points, list) or not 1 <= len(raw_points) <= _MAX_POINT_COUNT:
            raise CandidateParseError("points must be a nonempty bounded list")
        points = [
            _integer_list(
                point,
                label=f"points[{index}]",
                minimum_length=dimension,
                maximum_length=dimension,
                entry_bound=_MAX_POINT_COORDINATE,
            )
            for index, point in enumerate(raw_points)
        ]

        rotation, reflection, composition = _reflection_matrices(
            dimension,
            triple,
            normal,
        )
        determinant = _validate_reflection_matrices(
            rotation,
            reflection,
            composition,
        )
        orientation_preserving = determinant > 0
        transformed_points = [_transform_point(composition, point) for point in points]
        fixed_basis = _fixed_space_basis(composition)
        for vector in fixed_basis:
            if _transform_point(composition, vector) != list(vector):
                raise CandidateParseError("fixed basis vector is not fixed by M")
        rank = dimension - len(fixed_basis)
        if rank < 0:
            raise CandidateParseError("invalid fixed-space dimension")

        rotation_text = _matrix_texts(rotation)
        reflection_text = _matrix_texts(reflection)
        composition_text = _matrix_texts(composition)
        transformed_text = [_vector_texts(point) for point in transformed_points]
        basis_text = [_vector_texts(vector) for vector in fixed_basis]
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
        return answer, steps


register_verifier(LinearGroupVerifier)
register_verifier(AnalyticInequalityVerifier)
register_verifier(ReflectionIsometryVerifier)
