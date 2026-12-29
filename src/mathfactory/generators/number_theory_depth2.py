from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

MAX_SEQUENCE_N = 100_000
MAX_SEQUENCE_MODULUS = 1000
MAX_PISANO_MODULUS = 500
MAX_FACTORIZATION_N = 1_000_000
MAX_SMOOTH_B = 20
MAX_SMOOTH_X = 2000
MAX_CHEBYSHEV_X = 2000


def _integer_text(value: int) -> str:
    """Render an exact integer through the shared rational formatter."""
    return fraction_text(Fraction(value))


def _matrix_multiply_mod(
    left: list[list[int]],
    right: list[list[int]],
    modulus: int,
) -> list[list[int]]:
    return [
        [
            (left[0][0] * right[0][0] + left[0][1] * right[1][0]) % modulus,
            (left[0][0] * right[0][1] + left[0][1] * right[1][1]) % modulus,
        ],
        [
            (left[1][0] * right[0][0] + left[1][1] * right[1][0]) % modulus,
            (left[1][0] * right[0][1] + left[1][1] * right[1][1]) % modulus,
        ],
    ]


def _matrix_power_mod(p_value: int, q_value: int, n: int, modulus: int) -> list[list[int]]:
    """Return M^n mod m for M = [[P, -Q], [1, 0]] by binary exponentiation."""
    result = [[1 % modulus, 0], [0, 1 % modulus]]
    base = [[p_value % modulus, (-q_value) % modulus], [1 % modulus, 0]]
    exponent = n
    while exponent:
        if exponent & 1:
            result = _matrix_multiply_mod(result, base, modulus)
        base = _matrix_multiply_mod(base, base, modulus)
        exponent >>= 1
    return result


def _lucas_values_mod(
    p_value: int,
    n: int,
    modulus: int,
    matrix_power: list[list[int]],
) -> tuple[int, int]:
    """Read U_n and V_n from M^n using V_n = P*U_n + 2*(M^n)_{1,1}."""
    x_n = matrix_power[1][0]
    l_n = (p_value * x_n + 2 * matrix_power[1][1]) % modulus
    return x_n, l_n


def _fibonacci_prefix(modulus: int, count: int) -> list[int]:
    values: list[int] = []
    current, following = 0, 1 % modulus
    for _ in range(count):
        values.append(current)
        current, following = following, (current + following) % modulus
    return values


def _pisano_data(modulus: int) -> tuple[int, list[int]]:
    """Find pi(m) from the first return of the pair (0, 1) modulo m."""
    if modulus == 1:
        return 1, [0, 0]
    previous, current = 0, 1
    for index in range(1, 6 * modulus + 1):
        previous, current = current, (previous + current) % modulus
        if previous == 0 and current == 1:
            return index, [previous, current]
    raise ValueError("Pisano period search exceeded its proven bound")


def _factor_trial_division(value: int) -> list[list[int]]:
    factors: list[list[int]] = []
    remaining = value
    divisor = 2
    while divisor * divisor <= remaining:
        if remaining % divisor == 0:
            exponent = 0
            while remaining % divisor == 0:
                remaining //= divisor
                exponent += 1
            factors.append([divisor, exponent])
        divisor = 3 if divisor == 2 else divisor + 2
    if remaining > 1:
        factors.append([remaining, 1])
    return factors


def _largest_prime_factor(value: int) -> int:
    if value <= 1:
        return 1
    remaining = value
    largest = 1
    divisor = 2
    while divisor * divisor <= remaining:
        if remaining % divisor == 0:
            largest = divisor
            while remaining % divisor == 0:
                remaining //= divisor
        divisor = 3 if divisor == 2 else divisor + 2
    if remaining > 1:
        largest = remaining
    return largest


def _primes_up_to(limit: int) -> list[int]:
    if limit < 2:
        return []
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for candidate in range(2, math.isqrt(limit) + 1):
        if sieve[candidate]:
            start = candidate * candidate
            sieve[start : limit + 1 : candidate] = b"\x00" * (((limit - start) // candidate) + 1)
    return [value for value in range(2, limit + 1) if sieve[value]]


def _psi_exponent(prime: int, limit: int) -> int:
    exponent = 0
    power = prime
    while power <= limit:
        exponent += 1
        power *= prime
    return exponent


def _modular_mode(difficulty: int) -> str:
    return ("sequence", "pisano")[(difficulty // 5) % 2]


def _multiplicative_mode(difficulty: int) -> str:
    index = min(max((difficulty - 1) // 3, 0), 2)
    return ("factorization", "smooth_count", "chebyshev")[index]


@register_generator
class ModularSequenceGenerator(L3SpecGenerator):
    generator_id = "msc11_modular_sequence_v1"
    verifier_id = "msc11_modular_sequence_verifier_v1"
    msc_codes = ("11B39",)
    msc_primary = "11"
    branch_name = "number_theory_modular_sequences"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_modular_sequence_family"
    seed_scope = "msc11_modular_sequence_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = _modular_mode(difficulty)
        if mode == "sequence":
            n_upper = min(MAX_SEQUENCE_N, 1000 * difficulty * difficulty)
            modulus_upper = min(MAX_SEQUENCE_MODULUS, 100 * difficulty)
            parameter_bound = 5 + 5 * difficulty
            p_value = rng.randint(-parameter_bound, parameter_bound)
            q_value = rng.randint(-parameter_bound, parameter_bound)
            if p_value == 0 and q_value == 0:
                p_value = 1
            n = rng.randint(0, n_upper)
            modulus = rng.randint(2, modulus_upper)
            matrix_power = _matrix_power_mod(p_value, q_value, n, modulus)
            x_n, l_n = _lucas_values_mod(p_value, n, modulus, matrix_power)
            inputs = {
                "mode": mode,
                "P": p_value,
                "Q": q_value,
                "n": n,
                "modulus": modulus,
            }
            spec = {
                "spec_version": 1,
                "task_type": "modular_sequence",
                "inputs": inputs,
                "answer_schema": {
                    "kind": "json_object",
                    "fields": ["x_n_mod", "L_n_mod", "matrix_power"],
                },
            }
            answer = json_answer(
                {
                    "x_n_mod": x_n,
                    "L_n_mod": l_n,
                    "matrix_power": matrix_power,
                }
            )
            steps = (
                step_text(
                    "recurrence_parameters",
                    value=dict(inputs),
                    P=p_value,
                    Q=q_value,
                    n=n,
                    modulus=modulus,
                ),
                step_text("matrix_power", value=matrix_power),
                step_text(
                    "sequence_values",
                    value=[x_n, l_n],
                    x_n_mod=x_n,
                    L_n_mod=l_n,
                ),
            )
            structure_key = f"modular_sequence:sequence:P={p_value}:Q={q_value}:n={n}:m={modulus}"
            return spec, answer, steps, structure_key

        modulus_upper = min(MAX_PISANO_MODULUS, 100 * difficulty)
        modulus = rng.randint(1, modulus_upper)
        period, verification_pair = _pisano_data(modulus)
        prefix = _fibonacci_prefix(modulus, min(period, 20))
        pair_index = period
        inputs = {"mode": mode, "modulus": modulus}
        spec = {
            "spec_version": 1,
            "task_type": "modular_sequence",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "period",
                    "sequence_prefix",
                    "quotient_period_pair_index",
                ],
            },
        }
        answer = json_answer(
            {
                "period": period,
                "sequence_prefix": prefix,
                "quotient_period_pair_index": pair_index,
            }
        )
        steps = (
            step_text(
                "cycle_search",
                modulus=modulus,
                checked_range=[0, period],
                period=period,
                verification_pair=verification_pair,
            ),
        )
        structure_key = f"modular_sequence:pisano:m={modulus}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "sequence":
            return (
                "Let U_0 = 0, U_1 = 1, and U_k = P*U_(k-1) - Q*U_(k-2) "
                "for k >= 2. Let V_0 = 2, V_1 = P, and "
                "V_k = P*V_(k-1) - Q*V_(k-2). For "
                f"P = {values['P']}, Q = {values['Q']}, n = {values['n']}, "
                f"and modulus m = {values['modulus']}, compute U_n mod m and "
                "V_n mod m. Also compute M^n mod m for "
                "M = [[P, -Q], [1, 0]], reducing every matrix entry to "
                "[0, m-1]. The answer key x_n_mod is U_n mod m and L_n_mod is "
                "V_n mod m. Return a JSON object with keys x_n_mod, L_n_mod, "
                "and matrix_power, where matrix_power is the row-major 2 by 2 "
                "matrix M^n mod m."
            )
        return (
            f"Modulo m = {values['modulus']}, define F_0 = 0, F_1 = 1, and "
            "F_(k+1) = F_k + F_(k-1). The Pisano period pi(m) is the first "
            "positive integer t such that (F_t, F_(t+1)) = (0, 1) in "
            "(Z/mZ)^2. Find pi(m) by exact cycle detection. Let "
            "sequence_prefix be [F_0, F_1, ..., F_(min(pi(m),20)-1)] reduced "
            "modulo m, and let quotient_period_pair_index be the first "
            "positive pair index t in the quotient ring Z/mZ, which equals "
            "pi(m). Return a JSON object with keys period, sequence_prefix, "
            "and quotient_period_pair_index."
        )


@register_generator
class ModularSequenceWordProblemGenerator(ModularSequenceGenerator):
    generator_id = "msc11_modular_sequence_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "sequence":
            return (
                "A modular clock uses two Lucas recurrences. Write "
                "U_0 = 0, U_1 = 1, U_k = P*U_(k-1) - Q*U_(k-2), and "
                "V_0 = 2, V_1 = P, V_k = P*V_(k-1) - Q*V_(k-2). With "
                f"P = {values['P']}, Q = {values['Q']}, n = {values['n']}, "
                f"and m = {values['modulus']}, find U_n and V_n modulo m. "
                "Also form M = [[P, -Q], [1, 0]] and reduce M^n modulo m, "
                "with entries in [0, m-1]. The answer key x_n_mod is U_n mod m "
                "and L_n_mod is V_n mod m. Return JSON with keys x_n_mod, "
                "L_n_mod, and matrix_power (the row-major 2 by 2 matrix)."
            )
        return (
            "A Fibonacci clock runs modulo "
            f"m = {values['modulus']}. Starting with F_0 = 0 and F_1 = 1, "
            "iterate F_(k+1) = F_k + F_(k-1). The exact Pisano period is the "
            "smallest positive t for which the pair (F_t, F_(t+1)) equals "
            "(0, 1) modulo m. Return the period, the list of the first "
            "min(period,20) residues F_0 through F_(min(period,20)-1), and "
            "the quotient_period_pair_index, namely that first positive pair "
            "index t in Z/mZ. Return JSON with keys period, "
            "sequence_prefix, and quotient_period_pair_index."
        )


@register_generator
class MultiplicativeFunctionsGenerator(L3SpecGenerator):
    generator_id = "msc11_multiplicative_functions_v1"
    verifier_id = "msc11_multiplicative_functions_verifier_v1"
    msc_codes = ("11N37",)
    msc_primary = "11"
    branch_name = "number_theory_multiplicative_functions"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_multiplicative_functions_family"
    seed_scope = "msc11_multiplicative_functions_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = _multiplicative_mode(difficulty)
        if mode == "factorization":
            n_upper = min(MAX_FACTORIZATION_N, 100_000 * difficulty**2)
            n = rng.randint(2, n_upper)
            factorization = _factor_trial_division(n)
            omega = len(factorization)
            big_omega = sum(exponent for _, exponent in factorization)
            radical = math.prod(prime for prime, _ in factorization)
            if any(exponent > 1 for _, exponent in factorization):
                mobius = 0
            else:
                mobius = -1 if omega % 2 else 1
            inputs = {"mode": mode, "n": n}
            spec = {
                "spec_version": 1,
                "task_type": "multiplicative_functions",
                "inputs": inputs,
                "answer_schema": {
                    "kind": "json_object",
                    "fields": ["factorization", "omega", "Omega", "radical", "mobius"],
                },
            }
            answer = json_answer(
                {
                    "factorization": factorization,
                    "omega": omega,
                    "Omega": big_omega,
                    "radical": radical,
                    "mobius": mobius,
                }
            )
            steps = (
                step_text("factor_trial_division", value=factorization),
                step_text(
                    "functions",
                    omega=omega,
                    Omega=big_omega,
                    radical=radical,
                    mobius=mobius,
                ),
            )
            structure_key = f"multiplicative_functions:factorization:n={_integer_text(n)}"
            return spec, answer, steps, structure_key

        if mode == "smooth_count":
            x_upper = min(MAX_SMOOTH_X, 200 * difficulty)
            x_lower = max(1, x_upper // 2)
            x_value = rng.randint(x_lower, x_upper)
            b_upper = min(MAX_SMOOTH_B, 4 * difficulty)
            b_value = rng.randint(2, b_upper)
            smooth_numbers = [
                value for value in range(1, x_value + 1) if _largest_prime_factor(value) <= b_value
            ]
            smooth_count = len(smooth_numbers)
            inputs = {"mode": mode, "B": b_value, "x": x_value}
            spec = {
                "spec_version": 1,
                "task_type": "multiplicative_functions",
                "inputs": inputs,
                "answer_schema": {
                    "kind": "json_object",
                    "fields": ["smooth_count", "smooth_numbers"],
                },
            }
            answer = json_answer(
                {
                    "smooth_count": smooth_count,
                    "smooth_numbers": smooth_numbers,
                }
            )
            steps = (
                step_text(
                    "largest_prime_factor",
                    value=[[value, _largest_prime_factor(value)] for value in smooth_numbers],
                ),
                step_text("smooth_numbers", value=smooth_numbers),
            )
            structure_key = f"multiplicative_functions:smooth_count:B={b_value}:x={x_value}"
            return spec, answer, steps, structure_key

        x_upper = min(MAX_CHEBYSHEV_X, 200 * difficulty)
        lower_bound = rng.randint(2, x_upper - 1)
        x_value = rng.randint(lower_bound, x_upper)
        all_primes = _primes_up_to(x_value)
        primes = [prime for prime in all_primes if prime >= lower_bound]
        theta_terms = [[prime, 1] for prime in primes]
        psi_terms = []
        for prime in all_primes:
            power = prime
            exponent_count = 0
            while power <= x_value:
                if power >= lower_bound:
                    exponent_count += 1
                power *= prime
            if exponent_count:
                psi_terms.append([prime, exponent_count])
        theta_term_count = len(theta_terms)
        psi_term_count = sum(count for _, count in psi_terms)
        inputs = {"mode": mode, "lower": lower_bound, "x": x_value}
        spec = {
            "spec_version": 1,
            "task_type": "multiplicative_functions",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "theta_terms",
                    "psi_terms",
                    "theta_term_count",
                    "psi_term_count",
                ],
            },
        }
        answer = json_answer(
            {
                "theta_terms": theta_terms,
                "psi_terms": psi_terms,
                "theta_term_count": theta_term_count,
                "psi_term_count": psi_term_count,
            }
        )
        steps = (
            step_text("prime_sieve", primes=all_primes, interval_primes=primes),
            step_text(
                "chebyshev_terms",
                theta_terms=theta_terms,
                psi_terms=psi_terms,
            ),
            step_text(
                "chebyshev_term_counts",
                theta_term_count=theta_term_count,
                psi_term_count=psi_term_count,
            ),
        )
        structure_key = f"multiplicative_functions:chebyshev:lower={lower_bound}:x={x_value}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["mode"]
        if mode == "factorization":
            return (
                f"For the positive integer n = {values['n']}, compute its "
                "prime factorization as a list of [prime, exponent] pairs in "
                "increasing prime order. Also compute omega(n), the number of "
                "distinct prime factors; Omega(n), the number of prime factors "
                "counted with multiplicity; radical(n), the product of the "
                "distinct primes; and the Mobius value mu(n). Use the "
                "conventions factorization=[] and all four function values "
                "radical=1, omega=0, Omega=0, mu=1 when n = 1, and mu(n) = 0 "
                "if any exponent exceeds one. Return a JSON object with keys "
                "factorization, omega, Omega, radical, and mobius."
            )
        if mode == "smooth_count":
            return (
                f"Count the B-smooth positive integers up to x for "
                f"B = {values['B']} and x = {values['x']}. An integer is "
                "B-smooth exactly when its largest prime factor is at most B, "
                "and 1 is B-smooth. Enumerate the integers in increasing "
                "order. Return a JSON object with keys smooth_count (the "
                "number of such integers) and smooth_numbers (the complete "
                "increasing list)."
            )
        return (
            f"For the integer interval [{values['lower']}, {values['x']}], use "
            "exact integer encodings of the Chebyshev functions and no "
            "floating-point logarithms. Define theta_terms = [[p, 1] for each "
            "prime p in the interval], so sum_(lower<=p<=x) log(p) is "
            "represented by these terms. Define psi_terms = [[p, c_p]] where "
            "c_p counts the positive integers k with lower <= p^k <= x, so "
            "sum_(lower<=p^k<=x) log(p) is represented by these terms. Also "
            "return theta_term_count = number of primes in the interval and "
            "psi_term_count = sum c_p over all primes with c_p > 0 (the sum of "
            "the second components of psi_terms). theta_terms and psi_terms "
            "must each be ordered by increasing prime p, and psi_terms omits "
            "primes with c_p = 0. Return a JSON object with keys theta_terms, "
            "psi_terms, theta_term_count, and psi_term_count."
        )


@register_generator
class MultiplicativeFunctionsWordProblemGenerator(MultiplicativeFunctionsGenerator):
    generator_id = "msc11_multiplicative_functions_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["mode"]
        if mode == "factorization":
            return (
                "An arithmetic inventory problem starts with n = "
                f"{values['n']}. Write n as a product of prime powers, with "
                "the factorization recorded as increasing [prime, exponent] "
                "pairs. Report omega (distinct primes), Omega (prime factors "
                "with multiplicity), the radical (product of distinct "
                "primes), and the Mobius value mu(n). For n = 1 use the empty "
                "factorization, omega=0, Omega=0, radical=1, and mu=1; if a "
                "squared prime divides n, mu(n)=0, otherwise mu(n)=(-1)^omega. "
                "Return JSON with keys factorization, omega, Omega, radical, "
                "and mobius."
            )
        if mode == "smooth_count":
            return (
                "A smoothness audit keeps exactly those positive integers "
                f"up to {values['x']} whose largest prime factor does not "
                f"exceed B = {values['B']}. The integer 1 is smooth. List all "
                "of them in increasing order and report how many there are. "
                "Return JSON with keys smooth_count and smooth_numbers (the "
                "complete increasing list)."
            )
        return (
            "An exact prime-power encoding is required on the integer "
            f"interval [{values['lower']}, {values['x']}]. Represent "
            "theta = sum_(lower<=p<=x) log(p) by theta_terms = [[p,1]] for "
            "primes in the interval. For each prime p, let c_p count positive "
            "exponents k with lower <= p^k <= x; represent "
            "psi = sum_(lower<=p^k<=x) log(p) by psi_terms = [[p,c_p]]. Do "
            "not use floating point. Also return theta_term_count (the number "
            "of primes in the interval) and psi_term_count = sum c_p over all "
            "primes with c_p > 0, equivalently the sum of the second "
            "components of psi_terms. Both term lists must be ordered by "
            "increasing prime p, and psi_terms omits primes with c_p = 0. "
            "Return JSON with keys theta_terms, psi_terms, theta_term_count, "
            "and psi_term_count."
        )
