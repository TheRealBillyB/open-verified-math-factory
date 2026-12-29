from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

MAX_SEQUENCE_N = 100_000
MAX_SEQUENCE_MODULUS = 1000
MAX_PISANO_MODULUS = 500
MAX_PARAMETER = 1_000_000
MAX_FACTORIZATION_N = 1_000_000
MAX_SMOOTH_B = 20
MAX_SMOOTH_X = 2000
MAX_CHEBYSHEV_X = 2000


def _bounded_integer(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    exact = fraction_value(value, label=label)
    integer = exact.numerator
    if exact.denominator != 1 or not minimum <= integer <= maximum:
        rendered = fraction_text(Fraction(integer))
        raise CandidateParseError(f"{label}={rendered} is outside [{minimum}, {maximum}]")
    return integer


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
    result = [[1 % modulus, 0], [0, 1 % modulus]]
    base = [[p_value % modulus, (-q_value) % modulus], [1 % modulus, 0]]
    exponent = n
    while exponent:
        if exponent & 1:
            result = _matrix_multiply_mod(result, base, modulus)
        base = _matrix_multiply_mod(base, base, modulus)
        exponent >>= 1
    return result


def _lucas_values_by_recurrence(
    p_value: int,
    q_value: int,
    n: int,
    modulus: int,
) -> tuple[int, int]:
    """Independently iterate both recurrences modulo m."""
    if n == 0:
        return 0, 2 % modulus
    u_previous, u_current = 0, 1 % modulus
    v_previous, v_current = 2 % modulus, p_value % modulus
    for _ in range(2, n + 1):
        u_previous, u_current = (
            u_current,
            (p_value * u_current - q_value * u_previous) % modulus,
        )
        v_previous, v_current = (
            v_current,
            (p_value * v_current - q_value * v_previous) % modulus,
        )
    return u_current, v_current


def _fibonacci_prefix(modulus: int, count: int) -> list[int]:
    values: list[int] = []
    current, following = 0, 1 % modulus
    for _ in range(count):
        values.append(current)
        current, following = following, (current + following) % modulus
    return values


def _pisano_period(modulus: int) -> tuple[int, list[int]]:
    """Recompute the first return time of (F_t, F_(t+1)) to (0, 1)."""
    if modulus == 1:
        return 1, [0, 0]
    current_pair = (0, 1)
    for index in range(1, 6 * modulus + 1):
        current_pair = (
            current_pair[1],
            (current_pair[0] + current_pair[1]) % modulus,
        )
        if current_pair == (0, 1):
            return index, [0, 1]
    raise CandidateParseError("Pisano period exceeds the safe search bound")


def _factorization(value: int) -> list[list[int]]:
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


def _smooth_numbers(bound: int, limit: int) -> list[int]:
    """Sieve smallest prime factors, then retain integers smooth for bound."""
    if limit < 1:
        return []
    smallest_factor = [0] * (limit + 1)
    for candidate in range(2, limit + 1):
        if smallest_factor[candidate] == 0:
            for multiple in range(candidate, limit + 1, candidate):
                if smallest_factor[multiple] == 0:
                    smallest_factor[multiple] = candidate
    smooth = [1]
    for value in range(2, limit + 1):
        remaining = value
        largest = 1
        while remaining > 1:
            prime = smallest_factor[remaining]
            largest = prime
            while remaining % prime == 0:
                remaining //= prime
        if largest <= bound:
            smooth.append(value)
    return smooth


def _infer_modular_mode(inputs: Mapping[str, Any]) -> object:
    mode = inputs.get("mode")
    if mode is not None:
        return mode
    if "n" in inputs:
        return "sequence"
    if "modulus" in inputs:
        return "pisano"
    return None


def _infer_multiplicative_mode(inputs: Mapping[str, Any]) -> object:
    mode = inputs.get("mode")
    if mode is not None:
        return mode
    if "B" in inputs:
        return "smooth_count"
    if "n" in inputs:
        return "factorization"
    if "x" in inputs:
        return "chebyshev"
    return None


@register_verifier
class ModularSequenceVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_modular_sequence_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "modular_sequence":
            raise CandidateParseError("unexpected task_type for modular sequence verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = _infer_modular_mode(inputs)
        if mode == "sequence":
            p_value = _bounded_integer(
                inputs.get("P"),
                label="P",
                minimum=-MAX_PARAMETER,
                maximum=MAX_PARAMETER,
            )
            q_value = _bounded_integer(
                inputs.get("Q"),
                label="Q",
                minimum=-MAX_PARAMETER,
                maximum=MAX_PARAMETER,
            )
            n = _bounded_integer(
                inputs.get("n"),
                label="n",
                minimum=0,
                maximum=MAX_SEQUENCE_N,
            )
            modulus = _bounded_integer(
                inputs.get("modulus"),
                label="modulus",
                minimum=1,
                maximum=MAX_SEQUENCE_MODULUS,
            )
            matrix_power = _matrix_power_mod(p_value, q_value, n, modulus)
            x_n, l_n = _lucas_values_by_recurrence(p_value, q_value, n, modulus)
            answer = {
                "x_n_mod": x_n,
                "L_n_mod": l_n,
                "matrix_power": matrix_power,
            }
            steps = (
                step_text(
                    "recurrence_parameters",
                    value={
                        "mode": "sequence",
                        "P": p_value,
                        "Q": q_value,
                        "n": n,
                        "modulus": modulus,
                    },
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
            return answer, steps
        if mode == "pisano":
            modulus = _bounded_integer(
                inputs.get("modulus"),
                label="modulus",
                minimum=1,
                maximum=MAX_PISANO_MODULUS,
            )
            if "P" in inputs:
                fixed_p = _bounded_integer(
                    inputs.get("P"),
                    label="P",
                    minimum=-MAX_PARAMETER,
                    maximum=MAX_PARAMETER,
                )
                if fixed_p != 1:
                    raise CandidateParseError("Pisano mode requires P=1")
            if "Q" in inputs:
                fixed_q = _bounded_integer(
                    inputs.get("Q"),
                    label="Q",
                    minimum=-MAX_PARAMETER,
                    maximum=MAX_PARAMETER,
                )
                if fixed_q != -1:
                    raise CandidateParseError("Pisano mode requires Q=-1")
            period, verification_pair = _pisano_period(modulus)
            prefix = _fibonacci_prefix(modulus, min(period, 20))
            pair_index = period
            answer = {
                "period": period,
                "sequence_prefix": prefix,
                "quotient_period_pair_index": pair_index,
            }
            steps = (
                step_text(
                    "cycle_search",
                    modulus=modulus,
                    checked_range=[0, period],
                    period=period,
                    verification_pair=verification_pair,
                ),
            )
            return answer, steps
        raise CandidateParseError("unknown modular sequence mode")


@register_verifier
class MultiplicativeFunctionsVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_multiplicative_functions_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "multiplicative_functions":
            raise CandidateParseError("unexpected task_type for multiplicative-function verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = _infer_multiplicative_mode(inputs)
        if mode == "factorization":
            n = _bounded_integer(
                inputs.get("n"),
                label="n",
                minimum=1,
                maximum=MAX_FACTORIZATION_N,
            )
            factorization = _factorization(n)
            omega = len(factorization)
            big_omega = sum(exponent for _, exponent in factorization)
            radical = math.prod(prime for prime, _ in factorization)
            if any(exponent > 1 for _, exponent in factorization):
                mobius = 0
            else:
                mobius = -1 if omega % 2 else 1
            answer = {
                "factorization": factorization,
                "omega": omega,
                "Omega": big_omega,
                "radical": radical,
                "mobius": mobius,
            }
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
            return answer, steps
        if mode == "smooth_count":
            bound = _bounded_integer(
                inputs.get("B"),
                label="B",
                minimum=2,
                maximum=MAX_SMOOTH_B,
            )
            limit = _bounded_integer(
                inputs.get("x"),
                label="x",
                minimum=1,
                maximum=MAX_SMOOTH_X,
            )
            smooth_numbers = _smooth_numbers(bound, limit)
            smooth_count = len(smooth_numbers)
            answer = {
                "smooth_count": smooth_count,
                "smooth_numbers": smooth_numbers,
            }
            steps = (
                step_text(
                    "largest_prime_factor",
                    value=[[value, _largest_prime_factor(value)] for value in smooth_numbers],
                ),
                step_text("smooth_numbers", value=smooth_numbers),
            )
            return answer, steps
        if mode == "chebyshev":
            limit = _bounded_integer(
                inputs.get("x"),
                label="x",
                minimum=1,
                maximum=MAX_CHEBYSHEV_X,
            )
            lower = _bounded_integer(
                inputs.get("lower"),
                label="lower",
                minimum=1,
                maximum=limit,
            )
            all_primes = _primes_up_to(limit)
            primes = [prime for prime in all_primes if prime >= lower]
            theta_terms = [[prime, 1] for prime in primes]
            psi_terms = []
            for prime in all_primes:
                power = prime
                exponent_count = 0
                while power <= limit:
                    if power >= lower:
                        exponent_count += 1
                    power *= prime
                if exponent_count:
                    psi_terms.append([prime, exponent_count])
            theta_term_count = len(theta_terms)
            psi_term_count = sum(count for _, count in psi_terms)
            answer = {
                "theta_terms": theta_terms,
                "psi_terms": psi_terms,
                "theta_term_count": theta_term_count,
                "psi_term_count": psi_term_count,
            }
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
            return answer, steps
        raise CandidateParseError("unknown multiplicative-function mode")
