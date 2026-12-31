from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_MODULAR_FIELDS = [
    "square_multiply_trace",
    "power",
    "decomposition",
    "witness_checks",
]
_INTERPOLATION_FIELDS = [
    "coefficients",
    "evaluations",
    "residuals",
    "degree",
]
_CYCLIC_FIELDS = [
    "submodule_generated_by_a",
    "element_order",
    "quotient_size",
    "kernel_size",
    "image_size",
    "rank_nullity_holds",
]

_MODULAR_OUTPUT = (
    "Return a JSON object with exactly the keys square_multiply_trace, power, "
    "decomposition, and witness_checks. square_multiply_trace processes the "
    "binary digits of e from the most significant bit to the least significant "
    "bit; each record has keys bit, after_square, and result, where after_square "
    "is the running value squared modulo n and result is the value after the "
    "optional multiplication by a. power is the final value a^e mod n. "
    "decomposition is [s,d] with n-1 = 2^s*d and d odd. witness_checks has one "
    "record per supplied base, in the supplied order, with keys base, initial_x, "
    "passes, is_strong_pseudoprime, and failure_step. initial_x is base^d mod n; "
    "passes is true when the strong Miller-Rabin test passes; "
    "is_strong_pseudoprime is true only when passes is true and n is composite; "
    "failure_step is null on a pass and otherwise records the failing squaring "
    "index."
)
_INTERPOLATION_OUTPUT = (
    "Return a JSON object with exactly the keys coefficients, evaluations, "
    "residuals, and degree. coefficients lists the coefficients of the "
    "interpolating polynomial in ascending degree order, written as exact "
    "rational strings. evaluations lists p(q) for the query points in the "
    "supplied order. residuals lists p(x_i)-y_i for the interpolation points "
    "in the supplied order. degree is the actual degree of the interpolating "
    "polynomial."
)
_CYCLIC_OUTPUT = (
    "Return a JSON object with exactly the keys submodule_generated_by_a, "
    "element_order, quotient_size, kernel_size, image_size, and "
    "rank_nullity_holds. submodule_generated_by_a is the sorted list of "
    "distinct multiples of a modulo n. element_order is n/gcd(n,a), and "
    "quotient_size is gcd(n,a). kernel_size and image_size refer to "
    "multiplication by k on Z/nZ, and rank_nullity_holds records whether "
    "kernel_size*image_size equals n."
)

_SMALL_ODD_COMPOSITES = (9, 15, 21, 25, 27, 33, 35, 45, 49, 51, 63, 65, 69, 77, 81, 91, 95)
_SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67)
_CARMICHAEL = (561, 1105, 1729, 2465, 2821, 6601, 8911)
_MAX_MODULUS = 1_000_000
_MAX_EXPONENT = 1_000_000_000
_MAX_WITNESSES = 8
_MAX_POINTS = 12
_MAX_QUERY_POINTS = 8
_MAX_CYCLIC_MODULUS = 4096
_MAX_CYCLIC_ARGUMENT = 1_000_000


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def _next_prime(value: int) -> int:
    candidate = max(3, value)
    if candidate % 2 == 0:
        candidate += 1
    while not _is_prime(candidate):
        candidate += 2
    return candidate


def _random_odd(rng: random.Random, low: int, high: int) -> int:
    low = max(3, low)
    if low % 2 == 0:
        low += 1
    if high % 2 == 0:
        high -= 1
    if low > high:
        return low
    return rng.randrange(low, high + 1, 2)


def _fraction_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _fraction_list(values: list[Fraction]) -> list[int | str]:
    return [_fraction_input(value) for value in values]


def _square_multiply_trace(
    base: int, exponent: int, modulus: int
) -> tuple[list[dict[str, int]], int]:
    running = 1 % modulus
    trace: list[dict[str, int]] = []
    for bit_text in bin(exponent)[2:]:
        bit = int(bit_text)
        after_square = (running * running) % modulus
        running = (after_square * base) % modulus if bit else after_square
        trace.append({"bit": bit, "after_square": after_square, "result": running})
    return trace, running


def _odd_part_decomposition(modulus: int) -> tuple[int, int]:
    s = 0
    d = modulus - 1
    while d % 2 == 0:
        s += 1
        d //= 2
    return s, d


def _miller_rabin_witness(
    base: int,
    modulus: int,
    s: int,
    d: int,
    *,
    composite: bool,
) -> dict[str, Any]:
    initial_x = pow(base, d, modulus)
    x = initial_x
    passes = False
    failure_step: int | None = None
    if x == 1 or x == modulus - 1:
        passes = True
    else:
        for step in range(1, s):
            x = (x * x) % modulus
            if x == modulus - 1:
                passes = True
                break
            if x == 1:
                failure_step = step
                break
        if not passes and failure_step is None:
            failure_step = s - 1
    return {
        "base": base,
        "initial_x": initial_x,
        "passes": passes,
        "is_strong_pseudoprime": bool(composite and passes),
        "failure_step": failure_step,
    }


def _modular_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    max_modulus = 64 + 64 * difficulty * difficulty
    if difficulty <= 3:
        special_pool = [
            value
            for value in (_SMALL_PRIMES + _SMALL_ODD_COMPOSITES + _CARMICHAEL)
            if value <= max_modulus * 8
        ]
        if special_pool and rng.random() < 0.7:
            modulus = rng.choice(special_pool)
        else:
            modulus = _random_odd(rng, 3, max_modulus)
    else:
        modulus = _random_odd(rng, max(3, max_modulus // 4), max_modulus)
        roll = rng.random()
        if roll < 0.25:
            modulus = _next_prime(modulus)
        elif roll < 0.40:
            carmichael_pool = [
                value for value in _CARMICHAEL if value <= max_modulus and value >= 3
            ]
            if carmichael_pool:
                modulus = rng.choice(carmichael_pool)
    if modulus > _MAX_MODULUS:
        modulus = _MAX_MODULUS - 1

    exponent = rng.randrange(1 << (difficulty + 2))
    base = rng.randrange(1, modulus)
    witness_count = min(1 + difficulty // 3, 4)
    witness_count = max(1, min(witness_count, modulus - 1))
    witness_bases = rng.sample(range(1, modulus), witness_count)
    return {
        "n": modulus,
        "a": base,
        "e": exponent,
        "witness_bases": witness_bases,
    }


def _modular_prompt(inputs: dict[str, Any], *, word: bool) -> str:
    n = inputs["n"]
    a = inputs["a"]
    e = inputs["e"]
    bases = ", ".join(str(base) for base in inputs["witness_bases"])
    if word:
        opening = (
            "A cryptography exercise uses the odd modulus "
            f"n = {n}, the base a = {a}, and the exponent e = {e}. "
            f"The strong-test witness bases are {bases}. "
        )
    else:
        opening = (
            f"Let n = {n} be an odd modulus, a = {a}, and e = {e}. "
            f"Use the witness bases {bases} for the strong Miller-Rabin test. "
        )
    return (
        f"{opening}Compute a^e mod n by binary square-and-multiply, recording "
        "the trace for every binary digit. Decompose n-1 as 2^s*d with d odd, "
        "and run the strong Miller-Rabin witness test for each listed base. "
        f"{_MODULAR_OUTPUT}"
    )


def _vandermonde_matrix(
    xs: list[Fraction],
    ys: list[Fraction],
) -> list[list[Fraction]]:
    size = len(xs)
    return [[xs[row] ** column for column in range(size)] + [ys[row]] for row in range(size)]


def _solve_vandermonde(xs: list[Fraction], ys: list[Fraction]) -> list[Fraction]:
    size = len(xs)
    matrix = [[xs[row] ** column for column in range(size)] + [ys[row]] for row in range(size)]
    for column in range(size):
        pivot = next(row for row in range(column, size) if matrix[row][column] != 0)
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        pivot_value = matrix[column][column]
        matrix[column] = [value / pivot_value for value in matrix[column]]
        for row in range(size):
            if row == column:
                continue
            factor = matrix[row][column]
            if factor:
                matrix[row] = [
                    value - factor * pivot_entry
                    for value, pivot_entry in zip(matrix[row], matrix[column], strict=True)
                ]
    return [matrix[index][size] for index in range(size)]


def _evaluate_polynomial(coefficients: list[Fraction], point: Fraction) -> Fraction:
    value = Fraction(0)
    for coefficient in reversed(coefficients):
        value = value * point + coefficient
    return value


def _trim_polynomial(coefficients: list[Fraction]) -> list[Fraction]:
    trimmed = list(coefficients)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    return trimmed


def _sample_distinct_rationals(
    rng: random.Random,
    count: int,
    span: int,
    denominators: tuple[int, ...],
    *,
    excluded: set[Fraction] | None = None,
) -> list[Fraction]:
    excluded = excluded or set()
    values: list[Fraction] = []
    seen = set(excluded)
    for _ in range(4096):
        if len(values) == count:
            return values
        value = Fraction(rng.randint(-span, span), rng.choice(denominators))
        if value in seen:
            continue
        seen.add(value)
        values.append(value)
    raise RuntimeError("unable to sample enough distinct rational values")


def _interpolation_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    point_count = min(2 + difficulty // 2, 8)
    query_count = min(1 + difficulty // 4, 3)
    span = 4 + 2 * difficulty
    denominators = (1, 1, 2, 3, 4)
    y_bound = 5 + 5 * difficulty

    for _ in range(256):
        xs = _sample_distinct_rationals(rng, point_count, span, denominators)
        xs.sort()
        if point_count >= 3:
            gaps = [xs[index + 1] - xs[index] for index in range(point_count - 1)]
            if len(set(gaps)) == 1:
                continue
        ys = [
            Fraction(rng.randint(-y_bound, y_bound), rng.choice(denominators))
            for _ in range(point_count)
        ]
        coefficients = _trim_polynomial(_solve_vandermonde(xs, ys))
        if len(coefficients) == point_count and coefficients[-1] != 0:
            break
    else:
        raise RuntimeError("unable to generate a full-degree interpolation problem")

    queries = _sample_distinct_rationals(
        rng,
        query_count,
        span + 2,
        denominators,
        excluded=set(xs),
    )
    points = [[_fraction_input(x), _fraction_input(y)] for x, y in zip(xs, ys, strict=True)]
    return {
        "points": points,
        "query_points": [_fraction_input(query) for query in queries],
    }


def _interpolation_prompt(inputs: dict[str, Any], *, word: bool) -> str:
    point_text = ", ".join(f"p({point[0]}) = {point[1]}" for point in inputs["points"])
    query_text = ", ".join(str(query) for query in inputs["query_points"])
    degree_bound = len(inputs["points"]) - 1
    if word:
        opening = (
            "A calibration model uses a polynomial p through the exact "
            f"measurements {point_text}. The model must be evaluated at "
            f"{query_text}. "
        )
    else:
        opening = (
            f"Let p be the unique polynomial of degree at most {degree_bound} "
            f"satisfying {point_text}. Evaluate p at {query_text}. "
        )
    return (
        f"{opening}Find its coefficients in ascending order, verify the "
        "interpolation residuals, and report the polynomial degree. "
        f"{_INTERPOLATION_OUTPUT}"
    )


def _cyclic_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    low = max(1, 10 * (difficulty - 1))
    high = 30 * difficulty + 10
    if low > high:
        low = high
    n = rng.randint(low, high)
    spread = n * (1 + difficulty // 2)
    a = rng.randint(0, spread)
    k = rng.randint(0, spread)
    if rng.random() < 0.2:
        a = -a
    if rng.random() < 0.2:
        k = -k
    return {"n": n, "a": a, "k": k}


def _cyclic_prompt(inputs: dict[str, Any], *, word: bool) -> str:
    n = inputs["n"]
    a = inputs["a"]
    k = inputs["k"]
    if word:
        opening = (
            f"A finite cyclic module Z/{n}Z is written additively. "
            f"The element a = {a} generates a submodule H, and "
            f"multiplication by k = {k} defines an endomorphism. "
        )
    else:
        opening = (
            f"In the cyclic module Z/{n}Z, let H be the submodule generated "
            f"by a = {a}. Consider the multiplication map given by k = {k}. "
        )
    return (
        f"{opening}List the distinct elements of H, compute the additive order "
        "of a and the size of the quotient by H, then compute the kernel size "
        "and image size of multiplication by k and check the rank-nullity "
        f"identity. {_CYCLIC_OUTPUT}"
    )


@register_generator
class ModularExponentGenerator(L3SpecGenerator):
    generator_id = "msc11_modular_exponent_v1"
    verifier_id = "msc11_modular_exponent_verifier_v1"
    msc_codes = ("11Y11",)
    msc_primary = "11"
    branch_name = "modular_exponentiation"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_modular_exponent_family"
    seed_scope = "msc11_modular_exponent_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _modular_inputs(rng, difficulty)
        n = inputs["n"]
        a = inputs["a"]
        e = inputs["e"]
        witness_bases = inputs["witness_bases"]

        trace, power = _square_multiply_trace(a, e, n)
        s, d = _odd_part_decomposition(n)
        composite = not _is_prime(n)
        witness_checks = [
            _miller_rabin_witness(base, n, s, d, composite=composite) for base in witness_bases
        ]
        answer = {
            "square_multiply_trace": trace,
            "power": power,
            "decomposition": [s, d],
            "witness_checks": witness_checks,
        }
        spec = {
            "spec_version": 1,
            "task_type": "modular_exponent",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_MODULAR_FIELDS),
            },
        }
        steps = (
            step_text(
                "binary_power_trace",
                base=a,
                exponent=e,
                modulus=n,
                trace=trace,
                power=power,
            ),
            step_text("odd_part_decomposition", s=s, d=d),
            step_text(
                "miller_rabin_witnesses",
                s=s,
                d=d,
                is_composite=composite,
                witness_checks=witness_checks,
            ),
        )
        base_key = ",".join(str(base) for base in witness_bases)
        structure_key = f"modular_exponent:n={n}:a={a}:e={e}:bases={base_key}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _modular_prompt(spec["inputs"], word=False)


@register_generator
class ModularExponentWordProblemGenerator(ModularExponentGenerator):
    generator_id = "msc11_modular_exponent_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _modular_prompt(spec["inputs"], word=True)


@register_generator
class PolynomialInterpolationGenerator(L3SpecGenerator):
    generator_id = "msc13_polynomial_interpolation_v1"
    verifier_id = "msc13_polynomial_interpolation_verifier_v1"
    msc_codes = ("13B25",)
    msc_primary = "13"
    branch_name = "polynomial_interpolation"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc13_polynomial_interpolation_family"
    seed_scope = "msc13_polynomial_interpolation_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _interpolation_inputs(rng, difficulty)
        points = inputs["points"]
        xs = [Fraction(point[0]) for point in points]
        ys = [Fraction(point[1]) for point in points]
        queries = [Fraction(value) for value in inputs["query_points"]]

        coefficients = _trim_polynomial(_solve_vandermonde(xs, ys))
        evaluations = [_evaluate_polynomial(coefficients, query) for query in queries]
        residuals = [_evaluate_polynomial(coefficients, x) - y for x, y in zip(xs, ys, strict=True)]
        degree = len(coefficients) - 1
        answer = {
            "coefficients": [fraction_text(value) for value in coefficients],
            "evaluations": [fraction_text(value) for value in evaluations],
            "residuals": [fraction_text(value) for value in residuals],
            "degree": degree,
        }
        matrix = [[fraction_text(value) for value in row] for row in _vandermonde_matrix(xs, ys)]
        spec = {
            "spec_version": 1,
            "task_type": "polynomial_interpolation",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_INTERPOLATION_FIELDS),
            },
        }
        steps = (
            step_text(
                "vandermonde_or_divided_differences",
                x_values=[fraction_text(value) for value in xs],
                y_values=[fraction_text(value) for value in ys],
                vandermonde=matrix,
            ),
            step_text(
                "coefficients",
                coefficients=[fraction_text(value) for value in coefficients],
            ),
            step_text(
                "evaluation_residuals",
                query_points=[fraction_text(value) for value in queries],
                evaluations=[fraction_text(value) for value in evaluations],
                residuals=[fraction_text(value) for value in residuals],
                degree=degree,
            ),
        )
        point_key = ";".join(f"{x}:{y}" for x, y in points)
        query_key = ",".join(str(value) for value in inputs["query_points"])
        structure_key = f"polynomial_interpolation:points={point_key}:queries={query_key}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _interpolation_prompt(spec["inputs"], word=False)


@register_generator
class PolynomialInterpolationWordProblemGenerator(PolynomialInterpolationGenerator):
    generator_id = "msc13_polynomial_interpolation_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _interpolation_prompt(spec["inputs"], word=True)


@register_generator
class CyclicModuleGenerator(L3SpecGenerator):
    generator_id = "msc16_cyclic_module_v1"
    verifier_id = "msc16_cyclic_module_verifier_v1"
    msc_codes = ("16D25",)
    msc_primary = "16"
    branch_name = "finite_cyclic_modules"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc16_cyclic_module_family"
    seed_scope = "msc16_cyclic_module_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _cyclic_inputs(rng, difficulty)
        n = inputs["n"]
        a = inputs["a"]
        k = inputs["k"]

        submodule = sorted({(a * multiplier) % n for multiplier in range(n)})
        element_order = n // math.gcd(n, a)
        quotient_size = math.gcd(n, a)
        kernel_size = math.gcd(n, k)
        image_size = n // math.gcd(n, k)
        rank_nullity_holds = kernel_size * image_size == n
        answer = {
            "submodule_generated_by_a": submodule,
            "element_order": element_order,
            "quotient_size": quotient_size,
            "kernel_size": kernel_size,
            "image_size": image_size,
            "rank_nullity_holds": rank_nullity_holds,
        }
        spec = {
            "spec_version": 1,
            "task_type": "cyclic_module",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_CYCLIC_FIELDS),
            },
        }
        steps = (
            step_text(
                "generated_submodule",
                modulus=n,
                generator=a,
                normalized_generator=a % n,
                submodule=submodule,
            ),
            step_text(
                "element_order_quotient",
                element_order=element_order,
                quotient_size=quotient_size,
            ),
            step_text(
                "multiplication_kernel_image",
                multiplier=k,
                kernel_size=kernel_size,
                image_size=image_size,
                rank_nullity_holds=rank_nullity_holds,
            ),
        )
        structure_key = f"cyclic_module:n={n}:a={a}:k={k}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _cyclic_prompt(spec["inputs"], word=False)


@register_generator
class CyclicModuleWordProblemGenerator(CyclicModuleGenerator):
    generator_id = "msc16_cyclic_module_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _cyclic_prompt(spec["inputs"], word=True)
