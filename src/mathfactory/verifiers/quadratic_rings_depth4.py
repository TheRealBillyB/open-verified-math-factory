from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text

MAX_FORM_ENTRY = 1_000_000
MAX_RING_D = 10_000
MAX_RING_COORDINATE = 10_000
MAX_RING_PRIME = 10_000
MAX_GAUSSIAN_COORDINATE = 1_000_000
MAX_EUCLIDEAN_STEPS = 4096

Matrix = list[list[int]]
Gaussian = tuple[int, int]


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


def _require_exact_keys(inputs: Mapping[str, Any], expected: set[str]) -> None:
    if set(inputs) != expected:
        raise CandidateParseError("problem_spec inputs do not match the required schema")


def _bounded_integer(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum}, {maximum}]")
    return value


def _matrix_multiply(left: Matrix, right: Matrix) -> Matrix:
    return [
        [left[row][0] * right[0][column] + left[row][1] * right[1][column] for column in range(2)]
        for row in range(2)
    ]


def _form_transform_coefficients(
    a: int,
    b: int,
    c: int,
    transform: Matrix,
) -> tuple[int, int, int]:
    p_value, q_value = transform[0]
    r_value, s_value = transform[1]
    return (
        a * p_value * p_value + b * p_value * r_value + c * r_value * r_value,
        2 * a * p_value * q_value
        + b * (p_value * s_value + q_value * r_value)
        + 2 * c * r_value * s_value,
        a * q_value * q_value + b * q_value * s_value + c * s_value * s_value,
    )


def _gram_transform_matches(
    a: int,
    b: int,
    c: int,
    transform: Matrix,
    reduced_form: list[int],
) -> bool:
    gram = (
        (Fraction(a), Fraction(b, 2)),
        (Fraction(b, 2), Fraction(c)),
    )
    exact = tuple(tuple(Fraction(value) for value in row) for row in transform)
    product = [[Fraction(0) for _ in range(2)] for _ in range(2)]
    for row in range(2):
        for column in range(2):
            product[row][column] = sum(
                (exact[k][row] * gram[k][m] * exact[m][column] for k in range(2) for m in range(2)),
                Fraction(0),
            )
    reduced_a, reduced_b, reduced_c = reduced_form
    return product == [
        [Fraction(reduced_a), Fraction(reduced_b, 2)],
        [Fraction(reduced_b, 2), Fraction(reduced_c)],
    ]


def _is_reduced_form(a: int, b: int, c: int) -> bool:
    return a <= c and -a < b <= a and (a < c or b >= 0)


def _reduce_form_independently(
    a: int,
    b: int,
    c: int,
) -> tuple[list[int], Matrix, list[dict[str, Any]]]:
    current = [a, b, c]
    transform: Matrix = [[1, 0], [0, 1]]
    history: list[dict[str, Any]] = []
    for _ in range(MAX_EUCLIDEAN_STEPS):
        current_a, current_b, current_c = current
        if current_a > current_c or (current_a == current_c and current_b < 0):
            operation = [[0, -1], [1, 0]]
            current = [current_c, -current_b, current_a]
            transform = _matrix_multiply(transform, operation)
            history.append(
                {
                    "operation": "swap",
                    "matrix": operation,
                    "form": list(current),
                }
            )
            continue
        if current_b <= -current_a or current_b > current_a:
            shift = (current_a - current_b) // (2 * current_a)
            operation = [[1, shift], [0, 1]]
            current = [
                current_a,
                current_b + 2 * current_a * shift,
                current_a * shift * shift + current_b * shift + current_c,
            ]
            transform = _matrix_multiply(transform, operation)
            history.append(
                {
                    "operation": "shift",
                    "k": shift,
                    "matrix": operation,
                    "form": list(current),
                }
            )
            continue
        break
    else:
        raise CandidateParseError("binary quadratic form reduction exceeded its bound")

    if not _is_reduced_form(*current):
        raise CandidateParseError("binary quadratic form reduction did not reduce")
    if tuple(current) != _form_transform_coefficients(a, b, c, transform):
        raise CandidateParseError("reduction transform does not represent the reduced form")
    determinant = transform[0][0] * transform[1][1] - transform[0][1] * transform[1][0]
    if determinant != 1:
        raise CandidateParseError("reduction transform is not unimodular")
    if not _gram_transform_matches(a, b, c, transform, current):
        raise CandidateParseError("T^T Q T does not equal the reduced Gram matrix")
    return current, transform, history


@register_verifier
class BinaryQuadraticFormVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_binary_quadratic_form_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "binary_quadratic_form")
        _require_exact_keys(inputs, {"a", "b", "c"})
        a = _bounded_integer(
            inputs.get("a"),
            label="a",
            minimum=1,
            maximum=MAX_FORM_ENTRY,
        )
        b = _bounded_integer(
            inputs.get("b"),
            label="b",
            minimum=-MAX_FORM_ENTRY,
            maximum=MAX_FORM_ENTRY,
        )
        c = _bounded_integer(
            inputs.get("c"),
            label="c",
            minimum=1,
            maximum=MAX_FORM_ENTRY,
        )
        discriminant = b * b - 4 * a * c
        if discriminant >= 0:
            raise CandidateParseError("binary quadratic form must be positive definite")
        originally_reduced = _is_reduced_form(a, b, c)
        reduced_form, transform, history = _reduce_form_independently(a, b, c)
        answer = {
            "discriminant": discriminant,
            "reduced_form": reduced_form,
            "transform": transform,
            "is_reduced": originally_reduced,
        }
        steps = (
            step_text(
                "reduction_history",
                initial_form=[a, b, c],
                operations=history,
            ),
            step_text(
                "final_form_transform",
                reduced_form=reduced_form,
                transform=transform,
                discriminant=discriminant,
                is_reduced=originally_reduced,
            ),
        )
        return answer, steps


def _is_squarefree(value: int) -> bool:
    magnitude = abs(value)
    for divisor in range(2, math.isqrt(magnitude) + 1):
        if magnitude % (divisor * divisor) == 0:
            return False
    return True


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def _ring_inputs(inputs: Mapping[str, Any]) -> tuple[int, int, int, int]:
    keys = set(inputs)
    if keys == {"d", "coords", "p"}:
        raw_coordinates = inputs.get("coords")
        if not isinstance(raw_coordinates, list) or len(raw_coordinates) != 2:
            raise CandidateParseError("coords must be a [u,v] pair")
        u_value = _bounded_integer(
            raw_coordinates[0],
            label="u",
            minimum=-MAX_RING_COORDINATE,
            maximum=MAX_RING_COORDINATE,
        )
        v_value = _bounded_integer(
            raw_coordinates[1],
            label="v",
            minimum=-MAX_RING_COORDINATE,
            maximum=MAX_RING_COORDINATE,
        )
    elif keys == {"d", "u", "v", "p"}:
        u_value = _bounded_integer(
            inputs.get("u"),
            label="u",
            minimum=-MAX_RING_COORDINATE,
            maximum=MAX_RING_COORDINATE,
        )
        v_value = _bounded_integer(
            inputs.get("v"),
            label="v",
            minimum=-MAX_RING_COORDINATE,
            maximum=MAX_RING_COORDINATE,
        )
    elif keys == {"d", "coords", "u", "v", "p"}:
        raw_coordinates = inputs.get("coords")
        if not isinstance(raw_coordinates, list) or len(raw_coordinates) != 2:
            raise CandidateParseError("coords must be a [u,v] pair")
        u_value = _bounded_integer(
            inputs.get("u"),
            label="u",
            minimum=-MAX_RING_COORDINATE,
            maximum=MAX_RING_COORDINATE,
        )
        v_value = _bounded_integer(
            inputs.get("v"),
            label="v",
            minimum=-MAX_RING_COORDINATE,
            maximum=MAX_RING_COORDINATE,
        )
        if raw_coordinates != [u_value, v_value]:
            raise CandidateParseError("coords and u,v inputs disagree")
    else:
        raise CandidateParseError("problem_spec inputs do not match the required schema")

    d = _bounded_integer(
        inputs.get("d"),
        label="d",
        minimum=-MAX_RING_D,
        maximum=MAX_RING_D,
    )
    if d in (0, 1) or not _is_squarefree(d):
        raise CandidateParseError("d must be squarefree and different from 0 and 1")
    p = _bounded_integer(
        inputs.get("p"),
        label="p",
        minimum=3,
        maximum=MAX_RING_PRIME,
    )
    if p % 2 == 0 or not _is_prime(p):
        raise CandidateParseError("p must be an odd prime")
    return d, u_value, v_value, p


def _ring_basis(d: int) -> tuple[list[str], int]:
    if d % 4 == 1:
        return ["1", f"(1+sqrt({d}))/2"], d
    return ["1", f"sqrt({d})"], 4 * d


def _ring_norm(d: int, u: int, v: int) -> int:
    if d % 4 == 1:
        return u * u + u * v + v * v * ((1 - d) // 4)
    return u * u - d * v * v


def _ring_prime_splitting(d: int, p: int) -> str:
    discriminant = d if d % 4 == 1 else 4 * d
    if discriminant % p == 0:
        return "ramified"
    residue = pow(d % p, (p - 1) // 2, p)
    if residue == 1:
        return "split"
    if residue == p - 1:
        return "inert"
    raise CandidateParseError("prime splitting is inconsistent for an unramified prime")


@register_verifier
class QuadraticIntegerRingVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_quadratic_integer_ring_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "quadratic_integer_ring")
        d, u, v, p = _ring_inputs(inputs)
        basis, field_discriminant = _ring_basis(d)
        norm = _ring_norm(d, u, v)
        is_unit = norm in (-1, 1)
        splitting = _ring_prime_splitting(d, p)
        answer = {
            "integral_basis": basis,
            "field_discriminant": field_discriminant,
            "element_norm": str(norm),
            "is_unit": is_unit,
            "prime_splitting": splitting,
        }
        steps = (
            step_text(
                "basis_discriminant",
                integral_basis=basis,
                field_discriminant=field_discriminant,
            ),
            step_text("norm_unit", element_norm=str(norm), is_unit=is_unit),
            step_text("prime_split", prime_splitting=splitting),
        )
        return answer, steps


def _norm(value: Gaussian) -> int:
    return value[0] * value[0] + value[1] * value[1]


def _multiply(left: Gaussian, right: Gaussian) -> Gaussian:
    return (
        left[0] * right[0] - left[1] * right[1],
        left[0] * right[1] + left[1] * right[0],
    )


def _unit_multiples(value: Gaussian) -> list[Gaussian]:
    real, imaginary = value
    return [
        (real, imaginary),
        (-imaginary, real),
        (-real, -imaginary),
        (imaginary, -real),
    ]


def _canonical_associate(value: Gaussian) -> Gaussian:
    if value == (0, 0):
        return (0, 0)
    candidates = sorted(set(_unit_multiples(value)))
    first_quadrant = [
        candidate for candidate in candidates if candidate[0] > 0 and candidate[1] >= 0
    ]
    if len(first_quadrant) != 1:
        raise CandidateParseError("Gaussian associate normalization is not unique")
    return first_quadrant[0]


def _parse_gaussian(value: object, *, label: str) -> Gaussian:
    if not isinstance(value, list) or len(value) != 2:
        raise CandidateParseError(f"{label} must be an [x,y] pair")
    real = _bounded_integer(
        value[0],
        label=f"{label}.real",
        minimum=-MAX_GAUSSIAN_COORDINATE,
        maximum=MAX_GAUSSIAN_COORDINATE,
    )
    imaginary = _bounded_integer(
        value[1],
        label=f"{label}.imaginary",
        minimum=-MAX_GAUSSIAN_COORDINATE,
        maximum=MAX_GAUSSIAN_COORDINATE,
    )
    if (real, imaginary) == (0, 0):
        raise CandidateParseError(f"{label} must be nonzero")
    return real, imaginary


def _division(z: Gaussian, w: Gaussian) -> tuple[Gaussian, Gaussian]:
    norm_w = _norm(w)
    if norm_w == 0:
        raise CandidateParseError("Gaussian division by zero")
    real_exact = Fraction(z[0] * w[0] + z[1] * w[1], norm_w)
    imaginary_exact = Fraction(z[1] * w[0] - z[0] * w[1], norm_w)
    quotient = (
        math.floor(real_exact + Fraction(1, 2)),
        math.floor(imaginary_exact + Fraction(1, 2)),
    )
    product = _multiply(w, quotient)
    remainder = (z[0] - product[0], z[1] - product[1])
    if _norm(remainder) >= norm_w:
        raise CandidateParseError("Gaussian division failed the remainder norm bound")
    if (z[0], z[1]) != (
        product[0] + remainder[0],
        product[1] + remainder[1],
    ):
        raise CandidateParseError("Gaussian division reconstruction failed")
    return quotient, remainder


def _exact_divisor(dividend: Gaussian, divisor: Gaussian) -> Gaussian:
    if divisor == (0, 0):
        raise CandidateParseError("Gaussian divisor must be nonzero")
    norm_divisor = _norm(divisor)
    real_exact = Fraction(
        dividend[0] * divisor[0] + dividend[1] * divisor[1],
        norm_divisor,
    )
    imaginary_exact = Fraction(
        dividend[1] * divisor[0] - dividend[0] * divisor[1],
        norm_divisor,
    )
    if real_exact.denominator != 1 or imaginary_exact.denominator != 1:
        raise CandidateParseError("Gaussian gcd does not divide an input")
    quotient = (real_exact.numerator, imaginary_exact.numerator)
    if _multiply(divisor, quotient) != dividend:
        raise CandidateParseError("Gaussian divisibility reconstruction failed")
    return quotient


def _euclidean_gcd_independently(z: Gaussian, w: Gaussian) -> tuple[Gaussian, list[dict[str, Any]]]:
    current, divisor = z, w
    chain: list[dict[str, Any]] = []
    for _ in range(MAX_EUCLIDEAN_STEPS):
        if divisor == (0, 0):
            canonical = _canonical_associate(current)
            if _canonical_associate(canonical) != canonical:
                raise CandidateParseError("Gaussian gcd is not canonical")
            return canonical, chain
        quotient, remainder = _division(current, divisor)
        chain.append(
            {
                "dividend": [current[0], current[1]],
                "divisor": [divisor[0], divisor[1]],
                "quotient": [quotient[0], quotient[1]],
                "remainder": [remainder[0], remainder[1]],
            }
        )
        current, divisor = divisor, remainder
    raise CandidateParseError("Gaussian Euclidean algorithm exceeded its bound")


@register_verifier
class GaussianIntegerVerifier(L3SpecVerifierBase):
    verifier_id = "msc13_gaussian_integer_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "gaussian_integer")
        _require_exact_keys(inputs, {"z", "w"})
        z = _parse_gaussian(inputs.get("z"), label="z")
        w = _parse_gaussian(inputs.get("w"), label="w")

        nz = _norm(z)
        nw = _norm(w)
        quotient, remainder = _division(z, w)
        remainder_norm = _norm(remainder)
        remainder_norm_less = remainder_norm < nw
        if not remainder_norm_less:
            raise CandidateParseError("Gaussian remainder norm is not below N(w)")

        gcd, chain = _euclidean_gcd_independently(z, w)
        if not chain or chain[0]["dividend"] != [z[0], z[1]] or chain[0]["divisor"] != [w[0], w[1]]:
            raise CandidateParseError("Gaussian gcd chain does not start with the inputs")
        for index in range(1, len(chain)):
            previous = chain[index - 1]
            current = chain[index]
            if current["dividend"] != previous["divisor"]:
                raise CandidateParseError("Gaussian gcd chain is not linked")
            if current["divisor"] != previous["remainder"]:
                raise CandidateParseError("Gaussian gcd chain does not use prior remainders")
        _exact_divisor(z, gcd)
        _exact_divisor(w, gcd)
        if _canonical_associate(gcd) != gcd:
            raise CandidateParseError("Gaussian gcd is not in canonical associate form")

        associates_tuples = sorted(set(_unit_multiples(gcd)))
        if len(associates_tuples) != 4:
            raise CandidateParseError("Gaussian gcd must have four distinct associates")
        associates = [[value[0], value[1]] for value in associates_tuples]
        gcd_norm = _norm(gcd)
        z_is_unit = nz == 1
        w_is_unit = nw == 1
        are_associates = _canonical_associate(z) == _canonical_associate(w)

        answer = {
            "nz": nz,
            "nw": nw,
            "quotient": [quotient[0], quotient[1]],
            "remainder": [remainder[0], remainder[1]],
            "remainder_norm_less": remainder_norm_less,
            "gcd": [gcd[0], gcd[1]],
            "gcd_norm": gcd_norm,
            "associates": associates,
            "z_is_unit": z_is_unit,
            "w_is_unit": w_is_unit,
            "are_associates": are_associates,
        }
        steps = (
            step_text(
                "division",
                quotient=[quotient[0], quotient[1]],
                remainder=[remainder[0], remainder[1]],
                nz=nz,
                nw=nw,
                remainder_norm=remainder_norm,
                remainder_norm_less=remainder_norm_less,
            ),
            step_text("euclidean_gcd", gcd=[gcd[0], gcd[1]], gcd_norm=gcd_norm),
            step_text(
                "norm_unit_checks",
                z_is_unit=z_is_unit,
                w_is_unit=w_is_unit,
                are_associates=are_associates,
                associates=associates,
            ),
        )
        return answer, steps
