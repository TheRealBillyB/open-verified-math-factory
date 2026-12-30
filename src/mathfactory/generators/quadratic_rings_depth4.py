from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text

_BINARY_QUADRATIC_FORM_FIELDS = [
    "discriminant",
    "reduced_form",
    "transform",
    "is_reduced",
]
_QUADRATIC_INTEGER_RING_FIELDS = [
    "integral_basis",
    "field_discriminant",
    "element_norm",
    "is_unit",
    "prime_splitting",
]
_GAUSSIAN_INTEGER_FIELDS = [
    "nz",
    "nw",
    "quotient",
    "remainder",
    "remainder_norm_less",
    "gcd",
    "gcd_norm",
    "associates",
    "z_is_unit",
    "w_is_unit",
    "are_associates",
]

Matrix = list[list[int]]


def _is_squarefree(value: int) -> bool:
    magnitude = abs(value)
    if magnitude < 2:
        return True
    for divisor in range(2, math.isqrt(magnitude) + 1):
        if magnitude % (divisor * divisor) == 0:
            return False
    return True


def _squarefree_values(bound: int) -> list[int]:
    return [
        value for value in range(-bound, bound + 1) if value not in (0, 1) and _is_squarefree(value)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def _odd_primes_upto(bound: int) -> list[int]:
    return [value for value in range(3, bound + 1, 2) if _is_prime(value)]


def _matrix_multiply(left: Matrix, right: Matrix) -> Matrix:
    return [
        [left[row][0] * right[0][column] + left[row][1] * right[1][column] for column in range(2)]
        for row in range(2)
    ]


def _matrix_transpose(matrix: Matrix) -> Matrix:
    return [[matrix[0][0], matrix[1][0]], [matrix[0][1], matrix[1][1]]]


def _transform_coefficients(a: int, b: int, c: int, transform: Matrix) -> list[int]:
    p_value, q_value = transform[0]
    r_value, s_value = transform[1]
    return [
        a * p_value * p_value + b * p_value * r_value + c * r_value * r_value,
        2 * a * p_value * q_value
        + b * (p_value * s_value + q_value * r_value)
        + 2 * c * r_value * s_value,
        a * q_value * q_value + b * q_value * s_value + c * s_value * s_value,
    ]


def _gram_transform_is_exact(
    a: int,
    b: int,
    c: int,
    transform: Matrix,
    reduced_form: list[int],
) -> bool:
    gram = [
        [Fraction(a), Fraction(b, 2)],
        [Fraction(b, 2), Fraction(c)],
    ]
    exact_transform = [[Fraction(value) for value in row] for row in transform]
    transpose = _matrix_transpose(exact_transform)
    left = [
        [
            sum((transpose[row][index] * gram[index][column] for index in range(2)), Fraction(0))
            for column in range(2)
        ]
        for row in range(2)
    ]
    product = [
        [
            sum(
                (left[row][index] * exact_transform[index][column] for index in range(2)),
                Fraction(0),
            )
            for column in range(2)
        ]
        for row in range(2)
    ]
    reduced_a, reduced_b, reduced_c = reduced_form
    expected = [
        [Fraction(reduced_a), Fraction(reduced_b, 2)],
        [Fraction(reduced_b, 2), Fraction(reduced_c)],
    ]
    return product == expected


def _is_reduced_form(a: int, b: int, c: int) -> bool:
    return a <= c and -a < b <= a and (a < c or b >= 0)


def _reduce_binary_form(a: int, b: int, c: int) -> tuple[list[int], Matrix, list[dict[str, Any]]]:
    current_a, current_b, current_c = a, b, c
    transform: Matrix = [[1, 0], [0, 1]]
    operations: list[dict[str, Any]] = []
    for _ in range(4096):
        if current_a > current_c or (current_a == current_c and current_b < 0):
            matrix: Matrix = [[0, -1], [1, 0]]
            current_a, current_b, current_c = current_c, -current_b, current_a
            transform = _matrix_multiply(transform, matrix)
            operations.append(
                {
                    "operation": "swap",
                    "matrix": matrix,
                    "form": [current_a, current_b, current_c],
                }
            )
            continue
        if current_b <= -current_a or current_b > current_a:
            shift = (current_a - current_b) // (2 * current_a)
            matrix = [[1, shift], [0, 1]]
            current_c = current_a * shift * shift + current_b * shift + current_c
            current_b = current_b + 2 * current_a * shift
            transform = _matrix_multiply(transform, matrix)
            operations.append(
                {
                    "operation": "shift",
                    "k": shift,
                    "matrix": matrix,
                    "form": [current_a, current_b, current_c],
                }
            )
            continue
        break
    else:
        raise RuntimeError("binary quadratic form reduction did not terminate")

    reduced_form = [current_a, current_b, current_c]
    if not _is_reduced_form(current_a, current_b, current_c):
        raise RuntimeError("binary quadratic form reduction reached a non-reduced form")
    if _transform_coefficients(a, b, c, transform) != reduced_form:
        raise RuntimeError("binary quadratic form transform does not reproduce the reduction")
    if not _gram_transform_is_exact(a, b, c, transform, reduced_form):
        raise RuntimeError("binary quadratic form Gram transform failed")
    return reduced_form, transform, operations


@register_generator
class BinaryQuadraticFormGenerator(L3SpecGenerator):
    generator_id = "msc11_binary_quadratic_form_v1"
    verifier_id = "msc11_binary_quadratic_form_verifier_v1"
    msc_codes = ("11E12",)
    msc_primary = "11"
    branch_name = "binary_quadratic_forms"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_binary_quadratic_form_family"
    seed_scope = "msc11_binary_quadratic_form_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        coefficient_limit = 6 + 2 * difficulty
        a = rng.randint(1, coefficient_limit)
        c = rng.randint(1, coefficient_limit)
        max_b = math.isqrt(4 * a * c - 1)
        b = rng.randint(-max_b, max_b)
        discriminant = b * b - 4 * a * c
        if discriminant >= 0:
            raise RuntimeError("constructed binary quadratic form is not definite")

        originally_reduced = _is_reduced_form(a, b, c)
        reduced_form, transform, operations = _reduce_binary_form(a, b, c)
        answer = {
            "discriminant": discriminant,
            "reduced_form": reduced_form,
            "transform": transform,
            "is_reduced": originally_reduced,
        }
        spec = {
            "spec_version": 1,
            "task_type": "binary_quadratic_form",
            "inputs": {"a": a, "b": b, "c": c},
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_BINARY_QUADRATIC_FORM_FIELDS),
            },
        }
        steps = (
            step_text(
                "reduction_history",
                initial_form=[a, b, c],
                operations=operations,
            ),
            step_text(
                "final_form_transform",
                reduced_form=reduced_form,
                transform=transform,
                discriminant=discriminant,
                is_reduced=originally_reduced,
            ),
        )
        structure_key = f"binary_quadratic_form:a={a}:b={b}:c={c}"
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        a, b, c = values["a"], values["b"], values["c"]
        if word:
            intro = (
                "A two-dimensional lattice reduction task records the values of a "
                "positive-definite quadratic form on a basis. "
            )
        else:
            intro = ""
        return (
            f"{intro}Consider f(x,y) = a*x^2 + b*x*y + c*y^2 with "
            f"(a,b,c) = ({a},{b},{c}), so D = b^2 - 4*a*c is negative. Gauss "
            "reduction uses the variable substitution S: x = -y', y = x' when "
            "a > c (or a = c and b < 0), and otherwise uses x = x' + k*y', "
            "y = y' with k = floor((a-b)/(2*a)) whenever b is outside (-a,a]. "
            "Repeat these substitutions until the current form (A,B,C) satisfies "
            "A <= C, -A < B <= A, and B >= 0 when A = C. The reduced form is "
            "unique. Track the composition T of all variable-substitution "
            "matrices in the order in which they are applied, so the original "
            "form evaluated at T*[x,y] is A*x^2 + B*x*y + C*y^2. The transform "
            "T must have determinant 1. Return a JSON object with keys "
            "discriminant (the integer D of the input), reduced_form as [A,B,C], "
            "transform as the 2 by 2 integer matrix T, and is_reduced (true "
            "exactly when the input form already meets the reduced-form "
            "conditions above)."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class BinaryQuadraticFormWordProblemGenerator(BinaryQuadraticFormGenerator):
    generator_id = "msc11_binary_quadratic_form_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)


def _ring_basis_and_discriminant(d: int) -> tuple[list[str], int, str]:
    if d % 4 == 1:
        return ["1", f"(1+sqrt({d}))/2"], d, "(1+sqrt(d))/2"
    return ["1", f"sqrt({d})"], 4 * d, "sqrt(d)"


def _ring_element_norm(d: int, u: int, v: int) -> int:
    if d % 4 == 1:
        return u * u + u * v + ((1 - d) // 4) * v * v
    return u * u - d * v * v


def _prime_splitting(d: int, p: int) -> str:
    discriminant = d if d % 4 == 1 else 4 * d
    if discriminant % p == 0:
        return "ramified"
    legendre = pow(d % p, (p - 1) // 2, p)
    if legendre == 1:
        return "split"
    if legendre == p - 1:
        return "inert"
    raise ValueError("Legendre symbol is inconsistent with an unramified odd prime")


@register_generator
class QuadraticIntegerRingGenerator(L3SpecGenerator):
    generator_id = "msc11_quadratic_integer_ring_v1"
    verifier_id = "msc11_quadratic_integer_ring_verifier_v1"
    msc_codes = ("11R11",)
    msc_primary = "11"
    branch_name = "quadratic_integer_rings"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_quadratic_integer_ring_family"
    seed_scope = "msc11_quadratic_integer_ring_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        d_bound = max(8, 4 + 4 * difficulty)
        d = rng.choice(_squarefree_values(d_bound))
        coordinate_bound = 2 + difficulty
        u = rng.randint(-coordinate_bound, coordinate_bound)
        v = rng.randint(-coordinate_bound, coordinate_bound)
        basis, field_discriminant, _ = _ring_basis_and_discriminant(d)
        norm = _ring_element_norm(d, u, v)
        is_unit = abs(norm) == 1

        odd_prime_divisors = [
            prime
            for prime in _odd_primes_upto(abs(field_discriminant))
            if field_discriminant % prime == 0
        ]
        if odd_prime_divisors and rng.randrange(4) == 0:
            p = rng.choice(odd_prime_divisors)
        else:
            p = rng.choice(_odd_primes_upto(max(11, 6 * difficulty)))
        splitting = _prime_splitting(d, p)

        answer = {
            "integral_basis": basis,
            "field_discriminant": field_discriminant,
            "element_norm": str(norm),
            "is_unit": is_unit,
            "prime_splitting": splitting,
        }
        spec = {
            "spec_version": 1,
            "task_type": "quadratic_integer_ring",
            "inputs": {"d": d, "coords": [u, v], "p": p},
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_QUADRATIC_INTEGER_RING_FIELDS),
            },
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
        structure_key = f"quadratic_integer_ring:d={d}:u={u}:v={v}:p={p}"
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        d = values["d"]
        u, v = values["coords"]
        p = values["p"]
        if word:
            intro = (
                "An algebraic number theory calculation asks for an exact "
                "certificate for one element of a quadratic ring of integers. "
            )
        else:
            intro = ""
        return (
            f"{intro}Let K = Q(sqrt(d)) with d = {d}, and let O_K be its ring "
            "of integers. If d is congruent to 1 modulo 4, use the integral "
            "basis 1, omega where omega = (1+sqrt(d))/2 and the field "
            "discriminant is d; otherwise use the integral basis 1, omega "
            "where omega = sqrt(d) and the field discriminant is 4*d. Write "
            f"alpha = u + v*omega for (u,v) = ({u},{v}), and let p = {p}, an "
            "odd rational prime. Compute integral_basis as a list of the two "
            "basis strings (using 1, sqrt(d), or (1+sqrt(d))/2 with d "
            "replaced by its signed integer), field_discriminant, element_norm "
            "= Norm(alpha) as an integer string, is_unit (true exactly when "
            "the norm is 1 or -1), and prime_splitting. For prime_splitting, "
            "return ramified when p divides the field discriminant; otherwise "
            "return split when the Legendre symbol (d/p) = 1 and inert when "
            "(d/p) = -1. Return a JSON object with keys integral_basis, "
            "field_discriminant, element_norm, is_unit, and prime_splitting."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class QuadraticIntegerRingWordProblemGenerator(QuadraticIntegerRingGenerator):
    generator_id = "msc11_quadratic_integer_ring_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)


def _gaussian_norm(value: tuple[int, int]) -> int:
    return value[0] * value[0] + value[1] * value[1]


def _gaussian_multiply(left: tuple[int, int], right: tuple[int, int]) -> tuple[int, int]:
    return (
        left[0] * right[0] - left[1] * right[1],
        left[0] * right[1] + left[1] * right[0],
    )


def _gaussian_unit_multiples(value: tuple[int, int]) -> list[tuple[int, int]]:
    real, imaginary = value
    return [
        (real, imaginary),
        (-imaginary, real),
        (-real, -imaginary),
        (imaginary, -real),
    ]


def _canonical_gaussian_associate(value: tuple[int, int]) -> tuple[int, int]:
    candidates = sorted(set(_gaussian_unit_multiples(value)))
    first_quadrant = [
        candidate for candidate in candidates if candidate[0] > 0 and candidate[1] >= 0
    ]
    if len(first_quadrant) != 1:
        raise RuntimeError("Gaussian associate normalization is not unique")
    return first_quadrant[0]


def _gaussian_quotient(z: tuple[int, int], w: tuple[int, int]) -> tuple[int, int]:
    norm_w = _gaussian_norm(w)
    if norm_w == 0:
        raise ValueError("Gaussian division by zero")
    real_exact = Fraction(z[0] * w[0] + z[1] * w[1], norm_w)
    imaginary_exact = Fraction(z[1] * w[0] - z[0] * w[1], norm_w)
    real_quotient = math.floor(real_exact + Fraction(1, 2))
    imaginary_quotient = math.floor(imaginary_exact + Fraction(1, 2))
    return real_quotient, imaginary_quotient


def _gaussian_divmod(
    z: tuple[int, int],
    w: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    quotient = _gaussian_quotient(z, w)
    product = _gaussian_multiply(w, quotient)
    remainder = (z[0] - product[0], z[1] - product[1])
    return quotient, remainder


def _gaussian_gcd(z: tuple[int, int], w: tuple[int, int]) -> tuple[int, int]:
    current, divisor = z, w
    for _ in range(4096):
        if divisor == (0, 0):
            return _canonical_gaussian_associate(current)
        _, remainder = _gaussian_divmod(current, divisor)
        current, divisor = divisor, remainder
    raise RuntimeError("Gaussian Euclidean algorithm did not terminate")


@register_generator
class GaussianIntegerGenerator(L3SpecGenerator):
    generator_id = "msc13_gaussian_integer_v1"
    verifier_id = "msc13_gaussian_integer_verifier_v1"
    msc_codes = ("13F05",)
    msc_primary = "13"
    branch_name = "gaussian_integers"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc13_gaussian_integer_family"
    seed_scope = "msc13_gaussian_integer_family"
    answer_format = "json"

    @staticmethod
    def _random_nonzero(rng: random.Random, bound: int) -> tuple[int, int]:
        while True:
            value = (rng.randint(-bound, bound), rng.randint(-bound, bound))
            if value != (0, 0):
                return value

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        coordinate_bound = 3 + 2 * difficulty
        z = self._random_nonzero(rng, coordinate_bound)
        special = rng.randrange(12)
        if special == 0:
            w = z
        elif special == 1:
            w = _gaussian_unit_multiples(z)[rng.randrange(4)]
        elif special == 2:
            w = ((1, 0), (0, 1), (-1, 0), (0, -1))[rng.randrange(4)]
        else:
            w = self._random_nonzero(rng, coordinate_bound)

        nz = _gaussian_norm(z)
        nw = _gaussian_norm(w)
        quotient, remainder = _gaussian_divmod(z, w)
        if _gaussian_norm(remainder) >= nw:
            raise RuntimeError("Gaussian division remainder has excessive norm")
        gcd = _gaussian_gcd(z, w)
        gcd_norm = _gaussian_norm(gcd)
        associates = [list(value) for value in sorted(set(_gaussian_unit_multiples(gcd)))]
        z_is_unit = nz == 1
        w_is_unit = nw == 1
        are_associates = _canonical_gaussian_associate(z) == _canonical_gaussian_associate(w)

        answer = {
            "nz": nz,
            "nw": nw,
            "quotient": list(quotient),
            "remainder": list(remainder),
            "remainder_norm_less": True,
            "gcd": list(gcd),
            "gcd_norm": gcd_norm,
            "associates": associates,
            "z_is_unit": z_is_unit,
            "w_is_unit": w_is_unit,
            "are_associates": are_associates,
        }
        spec = {
            "spec_version": 1,
            "task_type": "gaussian_integer",
            "inputs": {"z": [z[0], z[1]], "w": [w[0], w[1]]},
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_GAUSSIAN_INTEGER_FIELDS),
            },
        }
        steps = (
            step_text(
                "division",
                quotient=list(quotient),
                remainder=list(remainder),
                nz=nz,
                nw=nw,
                remainder_norm=_gaussian_norm(remainder),
                remainder_norm_less=True,
            ),
            step_text("euclidean_gcd", gcd=list(gcd), gcd_norm=gcd_norm),
            step_text(
                "norm_unit_checks",
                z_is_unit=z_is_unit,
                w_is_unit=w_is_unit,
                are_associates=are_associates,
                associates=associates,
            ),
        )
        structure_key = f"gaussian_integer:z={z[0]},{z[1]}:w={w[0]},{w[1]}"
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        a, b = values["z"]
        c, d = values["w"]
        if word:
            intro = (
                "A Gaussian-lattice computation needs an exact division and "
                "greatest-common-divisor certificate. "
            )
        else:
            intro = ""
        return (
            f"{intro}Identify the pair [x,y] with the Gaussian integer x + y*i. "
            f"Let z = {a} + ({b})*i and w = {c} + ({d})*i, both nonzero. "
            "Write N(x+y*i) = x^2 + y^2, nz = N(z), and nw = N(w). Divide z "
            "by w using z/w = z*conjugate(w)/nw. Choose quotient = [qr,qi] by "
            "qr = floor(Re(z/w) + 1/2) and qi = floor(Im(z/w) + 1/2), where "
            "floor ties use exactly this rule, and put remainder = z - w*q. "
            "Compute the Euclidean gcd and normalize it to the canonical "
            "first-quadrant unit associate with positive real part and "
            "nonnegative imaginary part (if the real part is zero, use positive "
            "imaginary part); call the resulting pair gcd = [gr,gi]. Let "
            "gcd_norm = N(gcd), and let associates be the lexicographically "
            "sorted list of all four unit multiples of gcd, including gcd "
            "itself. Set z_is_unit and w_is_unit according to whether nz or nw "
            "equals 1, and set are_associates true exactly when z and w differ "
            "by multiplication by a unit. Return a JSON object with keys nz, "
            "nw, quotient, remainder, remainder_norm_less (whether "
            "N(remainder) < N(w)), gcd, gcd_norm, associates, z_is_unit, "
            "w_is_unit, and are_associates."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class GaussianIntegerWordProblemGenerator(GaussianIntegerGenerator):
    generator_id = "msc13_gaussian_integer_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)
