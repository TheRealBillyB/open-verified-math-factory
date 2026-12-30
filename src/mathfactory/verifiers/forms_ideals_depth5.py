from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text

MAX_MODULAR_TERMS = 128
MAX_HECKE_PAIRS = 12
MAX_HECKE_ARGUMENT = 10_000
MAX_HECKE_PRODUCT = 1_000_000
MAX_PRIME_CHECKS = 8
MAX_MODULAR_PRIME = 997
MAX_CONTINUED_FRACTION_INPUT = 1_000_000
MAX_CONTINUED_FRACTION_STEPS = 4096
MAX_GENERATORS = 12
MAX_EXPONENT = 16
MAX_DEGREE_VALUES = 8
MAX_DEGREE = 32


def _spec_inputs(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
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


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def _sigma_power_sum(exponent: int, value: int) -> int:
    if value == 0:
        return 1
    total = 0
    for divisor in range(1, math.isqrt(value) + 1):
        if value % divisor:
            continue
        total += pow(divisor, exponent)
        paired = value // divisor
        if paired != divisor:
            total += pow(paired, exponent)
    return total


@register_verifier
class ModularFormVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_modular_form_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_inputs(spec, "modular_form_hecke")
        _require_exact_keys(inputs, {"k", "n_terms", "coprime_pairs", "primes"})
        k = _bounded_integer(inputs.get("k"), label="k", minimum=4, maximum=6)
        if k not in (4, 6):
            raise CandidateParseError("k must be 4 or 6")
        n_terms = _bounded_integer(
            inputs.get("n_terms"),
            label="n_terms",
            minimum=0,
            maximum=MAX_MODULAR_TERMS,
        )

        raw_pairs = inputs.get("coprime_pairs")
        if not isinstance(raw_pairs, list) or len(raw_pairs) > MAX_HECKE_PAIRS:
            raise CandidateParseError("coprime_pairs must be a bounded list")
        pairs: list[tuple[int, int]] = []
        for raw_pair in raw_pairs:
            if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
                raise CandidateParseError("each Hecke pair must be [m,n]")
            m = _bounded_integer(
                raw_pair[0],
                label="m",
                minimum=1,
                maximum=MAX_HECKE_ARGUMENT,
            )
            n = _bounded_integer(
                raw_pair[1],
                label="n",
                minimum=1,
                maximum=MAX_HECKE_ARGUMENT,
            )
            if math.gcd(m, n) != 1:
                raise CandidateParseError("Hecke multiplicativity requires coprime m and n")
            if m * n > MAX_HECKE_PRODUCT:
                raise CandidateParseError("Hecke pair product exceeds the verifier bound")
            pairs.append((m, n))

        raw_primes = inputs.get("primes")
        if not isinstance(raw_primes, list) or len(raw_primes) > MAX_PRIME_CHECKS:
            raise CandidateParseError("primes must be a bounded list")
        primes: list[int] = []
        for raw_prime in raw_primes:
            prime = _bounded_integer(
                raw_prime,
                label="p",
                minimum=2,
                maximum=MAX_MODULAR_PRIME,
            )
            if not _is_prime(prime):
                raise CandidateParseError("prime_power_checks requires prime inputs")
            primes.append(prime)

        coefficient_values = [_sigma_power_sum(k - 1, index) for index in range(n_terms + 1)]
        q_coefficients = [str(value) for value in coefficient_values]
        hecke_checks = []
        for m, n in pairs:
            lhs = _sigma_power_sum(k - 1, m * n)
            rhs = _sigma_power_sum(k - 1, m) * _sigma_power_sum(k - 1, n)
            hecke_checks.append(
                {
                    "m": m,
                    "n": n,
                    "lhs": lhs,
                    "rhs": rhs,
                    "holds": lhs == rhs,
                }
            )
        prime_power_checks = []
        for prime in primes:
            lhs = _sigma_power_sum(k - 1, prime * prime)
            rhs = _sigma_power_sum(k - 1, prime) ** 2 - pow(prime, k - 1)
            prime_power_checks.append(
                {
                    "p": prime,
                    "lhs": lhs,
                    "rhs": rhs,
                    "holds": lhs == rhs,
                }
            )
        answer = {
            "q_coefficients": q_coefficients,
            "hecke_checks": hecke_checks,
            "prime_power_checks": prime_power_checks,
        }
        steps = (
            step_text(
                "divisor_sum_coefficients",
                k=k,
                n_terms=n_terms,
                q_coefficients=q_coefficients,
            ),
            step_text("hecke_multiplicativity", checks=hecke_checks),
            step_text("prime_power_relation", checks=prime_power_checks),
        )
        return answer, steps


def _continued_fraction_terms(numerator: int, denominator: int) -> list[int]:
    terms: list[int] = []
    current, divisor = numerator, denominator
    for _ in range(MAX_CONTINUED_FRACTION_STEPS):
        quotient = current // divisor
        terms.append(quotient)
        remainder = current - quotient * divisor
        if remainder == 0:
            return terms
        current, divisor = divisor, remainder
    raise CandidateParseError("continued fraction expansion exceeded its bound")


def _convergents(terms: Sequence[int]) -> list[list[int]]:
    p_previous, p_current = 0, 1
    q_previous, q_current = 1, 0
    convergents: list[list[int]] = []
    for term in terms:
        p_previous, p_current = p_current, term * p_current + p_previous
        q_previous, q_current = q_current, term * q_current + q_previous
        convergents.append([p_current, q_current])
    return convergents


@register_verifier
class ContinuedFractionVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_continued_fraction_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_inputs(spec, "continued_fraction")
        _require_exact_keys(inputs, {"p", "q"})
        p_value = _bounded_integer(
            inputs.get("p"),
            label="p",
            minimum=-MAX_CONTINUED_FRACTION_INPUT,
            maximum=MAX_CONTINUED_FRACTION_INPUT,
        )
        q_value = _bounded_integer(
            inputs.get("q"),
            label="q",
            minimum=1,
            maximum=MAX_CONTINUED_FRACTION_INPUT,
        )

        terms = _continued_fraction_terms(p_value, q_value)
        convergents = _convergents(terms)
        if any(convergent[1] <= 0 for convergent in convergents):
            raise CandidateParseError("continued fraction produced a nonpositive denominator")
        if Fraction(convergents[-1][0], convergents[-1][1]) != Fraction(p_value, q_value):
            raise CandidateParseError("continued fraction does not reconstruct p/q")

        determinant_values = [
            convergents[index][0] * convergents[index - 1][1]
            - convergents[index - 1][0] * convergents[index][1]
            for index in range(1, len(convergents))
        ]
        determinant_holds = all(
            value == (1 if index % 2 == 1 else -1)
            for index, value in enumerate(determinant_values, start=1)
        )
        answer = {
            "continued_fraction": terms,
            "convergents": convergents,
            "determinant_values": determinant_values,
            "determinant_holds": determinant_holds,
        }
        steps = (
            step_text(
                "euclidean_expansion",
                p=p_value,
                q=q_value,
                continued_fraction=terms,
            ),
            step_text("convergent_recurrence", convergents=convergents),
            step_text(
                "determinant_identity",
                determinant_values=determinant_values,
                determinant_holds=determinant_holds,
            ),
        )
        return answer, steps


def _dickson_minimal(generators: Sequence[Sequence[int]]) -> list[list[int]]:
    unique = sorted({tuple(generator) for generator in generators})
    minimal: list[tuple[int, ...]] = []
    for candidate in unique:
        divisible = False
        for other in unique:
            if other == candidate:
                continue
            if all(left <= right for left, right in zip(other, candidate, strict=True)):
                divisible = True
                break
        if not divisible:
            minimal.append(candidate)
    return [list(generator) for generator in minimal]


def _compositions(variable_count: int, degree: int) -> list[tuple[int, ...]]:
    if variable_count == 1:
        return [(degree,)]
    compositions: list[tuple[int, ...]] = []
    for first in range(degree + 1):
        compositions.extend(
            (first, *rest) for rest in _compositions(variable_count - 1, degree - first)
        )
    return compositions


def _direct_hilbert_count(
    minimal_generators: Sequence[Sequence[int]],
    variable_count: int,
    degree: int,
) -> int:
    count = 0
    for monomial in _compositions(variable_count, degree):
        if not any(
            all(generator[index] <= monomial[index] for index in range(variable_count))
            for generator in minimal_generators
        ):
            count += 1
    return count


def _inclusion_exclusion(
    minimal_generators: Sequence[Sequence[int]],
    variable_count: int,
    degree: int,
) -> tuple[int, list[dict[str, Any]]]:
    value = 0
    terms: list[dict[str, Any]] = []
    generator_count = len(minimal_generators)
    for mask in range(1 << generator_count):
        subset = [index for index in range(generator_count) if mask & (1 << index)]
        if subset:
            lcm = [
                max(minimal_generators[index][axis] for index in subset)
                for axis in range(variable_count)
            ]
        else:
            lcm = [0] * variable_count
        lcm_degree = sum(lcm)
        if lcm_degree > degree:
            continue
        count = math.comb(degree - lcm_degree + variable_count - 1, variable_count - 1)
        sign = -1 if len(subset) % 2 else 1
        value += sign * count
        terms.append(
            {
                "subset": subset,
                "lcm": lcm,
                "sign": sign,
                "count": count,
            }
        )
    return value, terms


@register_verifier
class MonomialIdealVerifier(L3SpecVerifierBase):
    verifier_id = "msc14_monomial_ideal_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_inputs(spec, "monomial_ideal")
        _require_exact_keys(inputs, {"variable_count", "generators", "degree_values"})
        variable_count = _bounded_integer(
            inputs.get("variable_count"),
            label="variable_count",
            minimum=2,
            maximum=3,
        )
        if variable_count not in (2, 3):
            raise CandidateParseError("variable_count must be 2 or 3")

        raw_generators = inputs.get("generators")
        if not isinstance(raw_generators, list) or not 1 <= len(raw_generators) <= MAX_GENERATORS:
            raise CandidateParseError("generators must be a bounded nonempty list")
        generators: list[list[int]] = []
        for raw_generator in raw_generators:
            if not isinstance(raw_generator, (list, tuple)) or len(raw_generator) != variable_count:
                raise CandidateParseError("each generator must have variable_count entries")
            generators.append(
                [
                    _bounded_integer(
                        entry,
                        label="generator exponent",
                        minimum=0,
                        maximum=MAX_EXPONENT,
                    )
                    for entry in raw_generator
                ]
            )

        raw_degrees = inputs.get("degree_values")
        if not isinstance(raw_degrees, list) or len(raw_degrees) > MAX_DEGREE_VALUES:
            raise CandidateParseError("degree_values must be a bounded list")
        degree_values = [
            _bounded_integer(
                degree,
                label="degree",
                minimum=0,
                maximum=MAX_DEGREE,
            )
            for degree in raw_degrees
        ]

        minimal_generators = _dickson_minimal(generators)
        hilbert_values: list[int] = []
        hilbert_checks: list[dict[str, Any]] = []
        for degree in degree_values:
            value, terms = _inclusion_exclusion(
                minimal_generators,
                variable_count,
                degree,
            )
            direct_count = _direct_hilbert_count(
                minimal_generators,
                variable_count,
                degree,
            )
            if value != direct_count:
                raise CandidateParseError(
                    "inclusion-exclusion disagrees with direct monomial enumeration"
                )
            hilbert_values.append(value)
            hilbert_checks.append(
                {
                    "degree": degree,
                    "terms": terms,
                    "hilbert_value": value,
                    "holds": True,
                }
            )

        answer = {
            "minimal_generators": minimal_generators,
            "hilbert_values": hilbert_values,
            "hilbert_checks": hilbert_checks,
        }
        steps = (
            step_text(
                "dickson_reduction",
                input_generators=generators,
                minimal_generators=minimal_generators,
            ),
            step_text(
                "hilbert_inclusion_exclusion",
                degree_values=degree_values,
                hilbert_values=hilbert_values,
                hilbert_checks=hilbert_checks,
            ),
        )
        return answer, steps
