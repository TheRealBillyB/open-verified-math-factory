from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text

_MODULAR_FORM_FIELDS = [
    "q_coefficients",
    "hecke_checks",
    "prime_power_checks",
]
_CONTINUED_FRACTION_FIELDS = [
    "continued_fraction",
    "convergents",
    "determinant_values",
    "determinant_holds",
]
_MONOMIAL_IDEAL_FIELDS = [
    "minimal_generators",
    "hilbert_values",
    "hilbert_checks",
]

_MODULAR_OUTPUT = (
    "Return a JSON object with exactly the keys q_coefficients, hecke_checks, "
    "and prime_power_checks. q_coefficients is the list [a(0),a(1),...,a(N)] "
    "with every coefficient written as a decimal integer string. For each "
    "supplied pair (m,n), in the supplied order, hecke_checks contains an "
    "object with keys m, n, lhs, rhs, holds: lhs is a(mn), rhs is a(m)a(n), "
    "and holds records whether those integers are equal. For each supplied "
    "prime p, in the supplied order, prime_power_checks contains an object "
    "with keys p, lhs, rhs, holds: lhs is a(p^2), rhs is "
    "a(p)^2-p^(k-1), and holds records whether those integers are equal."
)

_CONTINUED_FRACTION_OUTPUT = (
    "Return a JSON object with exactly the keys continued_fraction, "
    "convergents, determinant_values, and determinant_holds. "
    "continued_fraction is the list [a_0,a_1,...,a_m]. convergents is the "
    "list of pairs [P_k,Q_k] for k=0,...,m. determinant_values is the list "
    "for k=1,...,m of P_k*Q_(k-1)-P_(k-1)*Q_k. determinant_holds is true "
    "exactly when every determinant value equals (-1)^(k-1)."
)

_MONOMIAL_IDEAL_OUTPUT = (
    "Return a JSON object with exactly the keys minimal_generators, "
    "hilbert_values, and hilbert_checks. minimal_generators is the sorted "
    "list of exponent vectors that remain after Dickson reduction. "
    "hilbert_values is the list of counts H(d) for the requested degrees, "
    "in the order supplied. hilbert_checks has one entry per requested "
    "degree, in that same order. Each entry has keys degree, terms, "
    "hilbert_value, and holds. Each inclusion-exclusion term has keys "
    "subset, lcm, sign, and count, where subset lists zero-based indices "
    "of the minimal generators, lcm is their coordinatewise maximum exponent "
    "vector, sign is +1 for an even-sized subset and -1 for an odd-sized "
    "subset, and count is the number of degree-d monomials divisible by "
    "that lcm. holds records agreement with direct enumeration."
)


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


def _coprime_pair_candidates(limit: int) -> list[tuple[int, int]]:
    return [
        (left, right)
        for left in range(2, limit + 1)
        for right in range(left + 1, limit + 1)
        if math.gcd(left, right) == 1
    ]


def _modular_form_prompt(inputs: dict[str, Any], *, word: bool) -> str:
    k = inputs["k"]
    n_terms = inputs["n_terms"]
    pairs = inputs["coprime_pairs"]
    primes = inputs["primes"]
    pair_text = ", ".join(f"({pair[0]},{pair[1]})" for pair in pairs)
    prime_text = ", ".join(str(prime) for prime in primes)
    if word:
        opening = (
            "A modular-forms calculation needs a normalized Eisenstein "
            f"q-expansion of weight {k}, together with Hecke consistency "
            f"certificates. Write a(n) for the coefficient of q^n through "
            f"n = {n_terms}, with a(0) = 1. Use the coprime index pairs "
            f"{pair_text} and the primes {prime_text}. "
        )
    else:
        opening = (
            f"Let k = {k}, N = {n_terms}, and let a(n) be the coefficient "
            "of q^n in the normalized Eisenstein series of weight k. "
            f"Use the coprime index pairs {pair_text} and the primes "
            f"{prime_text}. "
        )
    return (
        f"{opening}For n >= 1 the coefficients are a(n) = "
        "sigma_(k-1)(n) = sum_{d|n} d^(k-1), and a(0) = 1. Thus the "
        "q-expansion is a(0) + sum_{n>=1} a(n)q^n. Compute every requested "
        "value with exact integer arithmetic. "
        f"{_MODULAR_OUTPUT}"
    )


@register_generator
class ModularFormGenerator(L3SpecGenerator):
    generator_id = "msc11_modular_form_v1"
    verifier_id = "msc11_modular_form_verifier_v1"
    msc_codes = ("11F11",)
    msc_primary = "11"
    branch_name = "modular_forms_hecke"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_modular_form_family"
    seed_scope = "msc11_modular_form_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        k = rng.choice((4, 6))
        n_terms = 6 + 2 * difficulty
        pair_limit = n_terms + 6
        pair_count = min(1 + difficulty // 3, 4)
        candidates = _coprime_pair_candidates(pair_limit)
        pairs = [list(pair) for pair in sorted(rng.sample(candidates, pair_count))]
        prime_pool = (2, 3, 5, 7, 11, 13)
        prime_count = min(1 + difficulty // 4, 3)
        primes = sorted(rng.sample(prime_pool, prime_count))

        coefficient_values = [_sigma_power_sum(k - 1, n) for n in range(n_terms + 1)]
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
        inputs = {
            "k": k,
            "n_terms": n_terms,
            "coprime_pairs": pairs,
            "primes": primes,
        }
        spec = {
            "spec_version": 1,
            "task_type": "modular_form_hecke",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_MODULAR_FORM_FIELDS),
            },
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
        pair_key = ";".join(f"{pair[0]},{pair[1]}" for pair in pairs)
        prime_key = ",".join(str(prime) for prime in primes)
        structure_key = f"modular_form_hecke:k={k}:N={n_terms}:pairs={pair_key}:primes={prime_key}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _modular_form_prompt(spec["inputs"], word=False)


@register_generator
class ModularFormWordProblemGenerator(ModularFormGenerator):
    generator_id = "msc11_modular_form_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _modular_form_prompt(spec["inputs"], word=True)


def _continued_fraction_terms(numerator: int, denominator: int) -> list[int]:
    terms: list[int] = []
    current, divisor = numerator, denominator
    for _ in range(4096):
        quotient = current // divisor
        terms.append(quotient)
        remainder = current - quotient * divisor
        if remainder == 0:
            return terms
        current, divisor = divisor, remainder
    raise RuntimeError("continued fraction expansion exceeded its bound")


def _convergents(terms: Sequence[int]) -> list[list[int]]:
    p_previous, p_current = 0, 1
    q_previous, q_current = 1, 0
    convergents: list[list[int]] = []
    for term in terms:
        p_previous, p_current = p_current, term * p_current + p_previous
        q_previous, q_current = q_current, term * q_current + q_previous
        convergents.append([p_current, q_current])
    return convergents


def _continued_fraction_prompt(inputs: dict[str, Any], *, word: bool) -> str:
    p_value = inputs["p"]
    q_value = inputs["q"]
    if word:
        opening = (
            "A rational calibration ratio has numerator "
            f"p = {p_value} and positive denominator q = {q_value}. "
            "Expand that ratio with the Euclidean floor-division algorithm, "
            "allowing negative quotients when the numerator is negative. "
        )
    else:
        opening = (
            f"Let p = {p_value} and q = {q_value}, where q > 0, and write "
            "p/q = [a_0;a_1,...,a_m] using floor division. "
        )
    return (
        f"{opening}Start with a_0 = floor(p/q). At each later step divide "
        "the previous positive denominator by the preceding nonnegative "
        "remainder and take the floor; stop when the remainder is zero. "
        "The convergents use P_(-2) = 0, P_(-1) = 1, Q_(-2) = 1, "
        "Q_(-1) = 0 and P_k = a_k P_(k-1) + P_(k-2), "
        "Q_k = a_k Q_(k-1) + Q_(k-2). "
        f"{_CONTINUED_FRACTION_OUTPUT}"
    )


@register_generator
class ContinuedFractionGenerator(L3SpecGenerator):
    generator_id = "msc11_continued_fraction_v1"
    verifier_id = "msc11_continued_fraction_verifier_v1"
    msc_codes = ("11J70",)
    msc_primary = "11"
    branch_name = "continued_fractions"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_continued_fraction_family"
    seed_scope = "msc11_continued_fraction_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        numerator_bound = 20 + 20 * difficulty
        denominator_bound = 10 * difficulty
        p_value = rng.randint(-numerator_bound, numerator_bound)
        q_value = rng.randint(1, denominator_bound)
        terms = _continued_fraction_terms(p_value, q_value)
        convergents = _convergents(terms)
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
        inputs = {"p": p_value, "q": q_value}
        spec = {
            "spec_version": 1,
            "task_type": "continued_fraction",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_CONTINUED_FRACTION_FIELDS),
            },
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
        structure_key = f"continued_fraction:p={p_value}:q={q_value}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _continued_fraction_prompt(spec["inputs"], word=False)


@register_generator
class ContinuedFractionWordProblemGenerator(ContinuedFractionGenerator):
    generator_id = "msc11_continued_fraction_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _continued_fraction_prompt(spec["inputs"], word=True)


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


def _monomial_ideal_prompt(inputs: dict[str, Any], *, word: bool) -> str:
    variable_count = inputs["variable_count"]
    generators = inputs["generators"]
    degree_values = inputs["degree_values"]
    generator_text = ", ".join(
        "(" + ",".join(str(entry) for entry in generator) + ")" for generator in generators
    )
    degree_text = ", ".join(str(degree) for degree in degree_values)
    variables = ",".join(f"x_{index + 1}" for index in range(variable_count))
    if word:
        opening = (
            "A monomial ideal is specified by exponent vectors in the "
            f"polynomial ring Q[{variables}]. The supplied exponent vectors "
            f"are {generator_text}, and the requested total degrees are "
            f"{degree_text}. "
        )
    else:
        opening = (
            f"Let R = Q[{variables}], and let I be the monomial ideal whose "
            f"generator exponent vectors are {generator_text}. For each "
            f"requested total degree d in {{{degree_text}}}, "
        )
    return (
        f"{opening}Write x^a for the monomial with exponent vector a. "
        "A generator a divides a monomial b exactly when a_i <= b_i for "
        "every coordinate. First remove repeated exponent vectors and every "
        "vector that is componentwise greater than or equal to another "
        "remaining vector; this is Dickson reduction. Sort the surviving "
        "exponent vectors lexicographically. For a degree d, count the "
        "nonnegative integer exponent vectors b with coordinate sum d that "
        "are not divisible by any surviving generator. Use inclusion-"
        "exclusion over coordinatewise-maximum lcms. "
        f"{_MONOMIAL_IDEAL_OUTPUT}"
    )


@register_generator
class MonomialIdealGenerator(L3SpecGenerator):
    generator_id = "msc14_monomial_ideal_v1"
    verifier_id = "msc14_monomial_ideal_verifier_v1"
    msc_codes = ("14M25",)
    msc_primary = "14"
    branch_name = "monomial_ideals"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc14_monomial_ideal_family"
    seed_scope = "msc14_monomial_ideal_family"
    answer_format = "json"

    @staticmethod
    def _random_generators(
        rng: random.Random,
        variable_count: int,
        count: int,
        exponent_bound: int,
    ) -> list[list[int]]:
        vectors: set[tuple[int, ...]] = set()
        while len(vectors) < count:
            vector = tuple(rng.randint(0, exponent_bound) for _ in range(variable_count))
            if any(vector):
                vectors.add(vector)
        result = [list(vector) for vector in vectors]
        if len(result) >= 2 and rng.random() < 0.85:
            source = result[rng.randrange(len(result))]
            for _ in range(32):
                candidate = list(source)
                axis = rng.randrange(variable_count)
                candidate[axis] += rng.randint(1, 3)
                if candidate not in result:
                    result.append(candidate)
                    break
        return sorted(result)

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        variable_count = 2 if difficulty <= 3 else rng.choice((2, 3))
        generator_count = min(2 + difficulty // 2, 7)
        exponent_bound = 2 + difficulty
        generators = self._random_generators(
            rng,
            variable_count,
            generator_count,
            exponent_bound,
        )
        degree_count = min(1 + difficulty // 3, 4)
        max_degree = 6 + difficulty
        degree_values = sorted(rng.sample(range(max_degree + 1), degree_count))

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
                raise RuntimeError("inclusion-exclusion disagrees with direct enumeration")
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
        inputs = {
            "variable_count": variable_count,
            "generators": generators,
            "degree_values": degree_values,
        }
        spec = {
            "spec_version": 1,
            "task_type": "monomial_ideal",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_MONOMIAL_IDEAL_FIELDS),
            },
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
        generator_key = ";".join(
            "(" + ",".join(str(entry) for entry in generator) + ")" for generator in generators
        )
        degree_key = ",".join(str(degree) for degree in degree_values)
        structure_key = (
            f"monomial_ideal:n={variable_count}:generators={generator_key}:degrees={degree_key}"
        )
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _monomial_ideal_prompt(spec["inputs"], word=False)


@register_generator
class MonomialIdealWordProblemGenerator(MonomialIdealGenerator):
    generator_id = "msc14_monomial_ideal_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _monomial_ideal_prompt(spec["inputs"], word=True)
