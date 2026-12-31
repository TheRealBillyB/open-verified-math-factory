from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, parse_bounded_fraction

MAX_MODULUS = 1_000_000
MAX_MODULAR_ARGUMENT = 1_000_000
MAX_EXPONENT = 1_000_000_000
MAX_WITNESSES = 8
MAX_POINTS = 12
MAX_QUERY_POINTS = 8
MAX_RATIONAL_NUMERATOR = 1_000_000
MAX_RATIONAL_DENOMINATOR = 1_000_000
MAX_CYCLIC_MODULUS = 4096
MAX_CYCLIC_ARGUMENT = 1_000_000


def _require_inputs(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1 or isinstance(spec.get("spec_version"), bool):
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


def _bounded_int(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} must lie in [{minimum},{maximum}]")
    return value


def _bounded_fraction(value: object, *, label: str) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError(f"{label} must be an exact rational")
    if isinstance(value, int):
        parsed = Fraction(value)
    elif isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is None:
            raise CandidateParseError(f"{label} must be an exact rational")
    else:
        raise CandidateParseError(f"{label} must be an exact rational")
    if abs(parsed.numerator) > MAX_RATIONAL_NUMERATOR:
        raise CandidateParseError(f"{label} numerator exceeds the verifier bound")
    if parsed.denominator > MAX_RATIONAL_DENOMINATOR:
        raise CandidateParseError(f"{label} denominator exceeds the verifier bound")
    return parsed


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def _square_multiply_trace(
    base: int,
    exponent: int,
    modulus: int,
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


def _solve_vandermonde(xs: list[Fraction], ys: list[Fraction]) -> list[Fraction]:
    """Solve the transposed Vandermonde system exactly by Gauss-Jordan elimination."""

    size = len(xs)
    matrix = [[xs[row] ** column for column in range(size)] + [ys[row]] for row in range(size)]
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if matrix[row][column] != 0),
            None,
        )
        if pivot is None:
            raise CandidateParseError("interpolation points do not determine a polynomial")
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


def _lagrange_evaluate(
    xs: list[Fraction],
    ys: list[Fraction],
    point: Fraction,
) -> Fraction:
    total = Fraction(0)
    for index, (x_value, y_value) in enumerate(zip(xs, ys, strict=True)):
        basis = Fraction(1)
        for other_index, other_x in enumerate(xs):
            if index == other_index:
                continue
            basis *= (point - other_x) / (x_value - other_x)
        total += y_value * basis
    return total


def _trim_polynomial(coefficients: list[Fraction]) -> list[Fraction]:
    trimmed = list(coefficients)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    return trimmed


@register_verifier
class ModularExponentVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_modular_exponent_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "modular_exponent")
        _require_exact_keys(inputs, {"n", "a", "e", "witness_bases"})
        modulus = _bounded_int(
            inputs.get("n"),
            label="n",
            minimum=3,
            maximum=MAX_MODULUS,
        )
        if modulus % 2 == 0:
            raise CandidateParseError("n must be odd")
        raw_a = _bounded_int(
            inputs.get("a"),
            label="a",
            minimum=-MAX_MODULAR_ARGUMENT,
            maximum=MAX_MODULAR_ARGUMENT,
        )
        exponent = _bounded_int(
            inputs.get("e"),
            label="e",
            minimum=0,
            maximum=MAX_EXPONENT,
        )
        raw_bases = inputs.get("witness_bases")
        if not isinstance(raw_bases, list) or not 1 <= len(raw_bases) <= MAX_WITNESSES:
            raise CandidateParseError("witness_bases must be a nonempty bounded list")
        witness_bases: list[int] = []
        for raw_base in raw_bases:
            base = _bounded_int(
                raw_base,
                label="base",
                minimum=-MAX_MODULAR_ARGUMENT,
                maximum=MAX_MODULAR_ARGUMENT,
            )
            base %= modulus
            if base == 0:
                raise CandidateParseError("witness bases must be nonzero modulo n")
            witness_bases.append(base)

        base = raw_a % modulus
        trace, power = _square_multiply_trace(base, exponent, modulus)
        s, d = _odd_part_decomposition(modulus)
        composite = not _is_prime(modulus)
        witness_checks = [
            _miller_rabin_witness(witness, modulus, s, d, composite=composite)
            for witness in witness_bases
        ]
        answer = {
            "square_multiply_trace": trace,
            "power": power,
            "decomposition": [s, d],
            "witness_checks": witness_checks,
        }
        steps = (
            step_text(
                "binary_power_trace",
                base=base,
                exponent=exponent,
                modulus=modulus,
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
        return answer, steps


@register_verifier
class PolynomialInterpolationVerifier(L3SpecVerifierBase):
    verifier_id = "msc13_polynomial_interpolation_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "polynomial_interpolation")
        _require_exact_keys(inputs, {"points", "query_points"})
        raw_points = inputs.get("points")
        if not isinstance(raw_points, list) or not 1 <= len(raw_points) <= MAX_POINTS:
            raise CandidateParseError("points must be a nonempty bounded list")
        xs: list[Fraction] = []
        ys: list[Fraction] = []
        seen_x: set[Fraction] = set()
        for raw_point in raw_points:
            if not isinstance(raw_point, (list, tuple)) or len(raw_point) != 2:
                raise CandidateParseError("each interpolation point must be [x,y]")
            x_value = _bounded_fraction(raw_point[0], label="point x")
            y_value = _bounded_fraction(raw_point[1], label="point y")
            if x_value in seen_x:
                raise CandidateParseError("interpolation points must have distinct x")
            seen_x.add(x_value)
            xs.append(x_value)
            ys.append(y_value)
        raw_queries = inputs.get("query_points")
        if not isinstance(raw_queries, list) or len(raw_queries) > MAX_QUERY_POINTS:
            raise CandidateParseError("query_points must be a bounded list")
        queries = [_bounded_fraction(value, label="query point") for value in raw_queries]

        coefficients = _trim_polynomial(_solve_vandermonde(xs, ys))
        for x_value, y_value in zip(xs, ys, strict=True):
            if _evaluate_polynomial(coefficients, x_value) != y_value:
                raise CandidateParseError("interpolating polynomial failed a node check")
        for query in queries:
            if _evaluate_polynomial(coefficients, query) != _lagrange_evaluate(
                xs,
                ys,
                query,
            ):
                raise CandidateParseError("interpolation methods disagree at a query")
        evaluations = [_evaluate_polynomial(coefficients, query) for query in queries]
        residuals = [
            _evaluate_polynomial(coefficients, x_value) - y_value
            for x_value, y_value in zip(xs, ys, strict=True)
        ]
        if any(residuals):
            raise CandidateParseError("interpolation residuals must vanish")
        degree = len(coefficients) - 1
        answer = {
            "coefficients": [fraction_text(value) for value in coefficients],
            "evaluations": [fraction_text(value) for value in evaluations],
            "residuals": [fraction_text(value) for value in residuals],
            "degree": degree,
        }
        matrix = [
            [fraction_text(value) for value in row]
            for row in (
                [xs[row] ** column for column in range(len(xs))] + [ys[row]]
                for row in range(len(xs))
            )
        ]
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
        return answer, steps


@register_verifier
class CyclicModuleVerifier(L3SpecVerifierBase):
    verifier_id = "msc16_cyclic_module_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "cyclic_module")
        _require_exact_keys(inputs, {"n", "a", "k"})
        n = _bounded_int(
            inputs.get("n"),
            label="n",
            minimum=1,
            maximum=MAX_CYCLIC_MODULUS,
        )
        a = _bounded_int(
            inputs.get("a"),
            label="a",
            minimum=-MAX_CYCLIC_ARGUMENT,
            maximum=MAX_CYCLIC_ARGUMENT,
        )
        k = _bounded_int(
            inputs.get("k"),
            label="k",
            minimum=-MAX_CYCLIC_ARGUMENT,
            maximum=MAX_CYCLIC_ARGUMENT,
        )

        normalized_a = a % n
        submodule = sorted({(normalized_a * multiplier) % n for multiplier in range(n)})
        element_order = n // math.gcd(n, normalized_a)
        quotient_size = math.gcd(n, normalized_a)
        kernel_size = sum(1 for value in range(n) if (k * value) % n == 0)
        image_size = len({(k * value) % n for value in range(n)})
        if len(submodule) != element_order or quotient_size * element_order != n:
            raise CandidateParseError("cyclic submodule order relations do not hold")
        if kernel_size != math.gcd(n, k) or image_size != n // math.gcd(n, k):
            raise CandidateParseError("multiplication rank-nullity relations do not hold")
        rank_nullity_holds = kernel_size * image_size == n
        answer = {
            "submodule_generated_by_a": submodule,
            "element_order": element_order,
            "quotient_size": quotient_size,
            "kernel_size": kernel_size,
            "image_size": image_size,
            "rank_nullity_holds": rank_nullity_holds,
        }
        steps = (
            step_text(
                "generated_submodule",
                modulus=n,
                generator=a,
                normalized_generator=normalized_a,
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
        return answer, steps
