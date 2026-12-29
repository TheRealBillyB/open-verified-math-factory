from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    old_r, r = abs(a), abs(b)
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_s, s = s, old_s - quotient * s
        old_t, t = t, old_t - quotient * t
    if a < 0:
        old_s = -old_s
    if b < 0:
        old_t = -old_t
    return old_r, old_s, old_t


def _canonical_diophantine(
    a: int,
    b: int,
    c: int,
) -> tuple[int, int, int, int, int]:
    divisor, x_coeff, y_coeff = _egcd(a, b)
    if divisor == 0:
        return 0, 0, 0, 0, 0
    if c % divisor:
        return divisor, 0, 0, 0, 0
    if b == 0:
        return divisor, c // a, 0, 0, -a // divisor
    x_base = x_coeff * (c // divisor)
    y_base = y_coeff * (c // divisor)
    step_x = b // divisor
    step_y = -a // divisor
    x0 = x_base % abs(step_x)
    multiplier = (x0 - x_base) // step_x
    y0 = y_base + step_y * multiplier
    return divisor, x0, y0, step_x, step_y


@register_verifier
class LinearDiophantineVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_linear_diophantine_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "linear_diophantine":
            raise CandidateParseError("unexpected task_type for Diophantine verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        a = inputs.get("a")
        b = inputs.get("b")
        c = inputs.get("c")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b, c)) or (
            a == 0 and b == 0
        ):
            raise CandidateParseError("invalid Diophantine coefficients")
        divisor, x0, y0, step_x, step_y = _canonical_diophantine(a, b, c)
        solvable = divisor != 0 and c % divisor == 0
        answer = {
            "solvable": solvable,
            "gcd": divisor,
            "x0": x0,
            "y0": y0,
            "step_x": step_x,
            "step_y": step_y,
        }
        steps = (
            step_text("gcd", value=divisor),
            step_text("particular_solution", value=[x0, y0]),
            step_text("general_solution_step", value=[step_x, step_y]),
        )
        return answer, steps


MAX_RESIDUE_MODULUS = 10_000


def _is_odd_composite(value: int) -> bool:
    return value >= 9 and value % 2 == 1 and not sp.isprime(value)


def _jacobi(a: int, n: int) -> int:
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


@register_verifier
class QuadraticResidueVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_quadratic_residue_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "quadratic_residue":
            raise CandidateParseError("unexpected task_type for residue verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        modulus = inputs.get("modulus")
        value = inputs.get("value")
        if (
            mode not in {"legendre", "jacobi"}
            or isinstance(modulus, bool)
            or not isinstance(modulus, int)
            or modulus < 3
            or modulus > MAX_RESIDUE_MODULUS
            or modulus % 2 == 0
            or isinstance(value, bool)
            or not isinstance(value, int)
        ):
            raise CandidateParseError("invalid residue inputs")
        if mode == "legendre":
            if not sp.isprime(modulus):
                raise CandidateParseError("Legendre mode requires a prime")
            roots = [
                candidate
                for candidate in range(modulus)
                if candidate * candidate % modulus == value % modulus
            ]
        else:
            if not _is_odd_composite(modulus):
                raise CandidateParseError("Jacobi mode requires an odd composite modulus >= 9")
            roots = []
        jacobi = _jacobi(value, modulus)
        gcd = math.gcd(value, modulus)
        # Legendre convention: is_residue=(a/p)==1 even if roots=[0] when p|a.
        # Composite Jacobi convention: is_residue=false and roots=[] are placeholders.
        is_residue = jacobi == 1 if mode == "legendre" else False
        answer = {
            "jacobi": jacobi,
            "gcd": gcd,
            "is_residue": is_residue,
            "roots": roots,
        }
        steps = (
            step_text("jacobi_symbol", value=jacobi),
            step_text("gcd", value=gcd),
            step_text(
                "residue_test",
                is_residue=is_residue,
                roots=roots,
            ),
        )
        return answer, steps


def _factorize(value: int) -> dict[int, int]:
    factors: dict[int, int] = {}
    divisor = 2
    while divisor * divisor <= value:
        while value % divisor == 0:
            factors[divisor] = factors.get(divisor, 0) + 1
            value //= divisor
        divisor += 1
    if value > 1:
        factors[value] = factors.get(value, 0) + 1
    return factors


def _divisors(value: int) -> list[int]:
    result = [1]
    for prime, exponent in _factorize(value).items():
        result = [base * prime**power for base in result for power in range(exponent + 1)]
    return sorted(result)


def _mobius(value: int) -> int:
    factors = _factorize(value)
    if any(exponent > 1 for exponent in factors.values()):
        return 0
    return -1 if len(factors) % 2 else 1


@register_verifier
class ArithmeticFunctionsVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_arithmetic_functions_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "arithmetic_functions":
            raise CandidateParseError("unexpected task_type for arithmetic verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        value = inputs.get("n")
        raw_sums = inputs.get("divisor_sums")
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= 100_000
            or not isinstance(raw_sums, list)
        ):
            raise CandidateParseError("invalid arithmetic-function inputs")
        divisors = _divisors(value)
        if len(raw_sums) != len(divisors):
            raise CandidateParseError("divisor table has incorrect length")
        sums = {}
        for index, entry in enumerate(raw_sums):
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or isinstance(entry[0], bool)
                or not isinstance(entry[0], int)
                or entry[0] != divisors[index]
                or isinstance(entry[1], bool)
                or not isinstance(entry[1], int)
            ):
                raise CandidateParseError("invalid divisor-sum entry")
            sums[entry[0]] = entry[1]
        inversion = []
        for divisor in divisors:
            total = 0
            for other in divisors:
                if divisor % other == 0:
                    total += _mobius(divisor // other) * sums[other]
            inversion.append(total)
        factors = _factorize(value)
        phi = value
        sigma = 1
        tau = 1
        for prime, exponent in factors.items():
            phi = phi // prime * (prime - 1)
            sigma *= (prime ** (exponent + 1) - 1) // (prime - 1)
            tau *= exponent + 1
        answer = {
            "phi": phi,
            "sigma": sigma,
            "tau": tau,
            "mobius_inversion": inversion,
        }
        steps = (
            step_text(
                "arithmetic_functions",
                phi=phi,
                sigma=sigma,
                tau=tau,
            ),
            step_text("mobius_inversion", value=inversion),
        )
        return answer, steps


def _fundamental_pell(d_value: int) -> tuple[int, int]:
    a0 = math.isqrt(d_value)
    if a0 * a0 == d_value:
        raise CandidateParseError("D must be nonsquare")
    m = 0
    d = 1
    a = a0
    p_previous, p_current = 1, a0
    q_previous, q_current = 0, 1
    while True:
        m = d * a - m
        d = (d_value - m * m) // d
        a = (a0 + m) // d
        p_previous, p_current = p_current, a * p_current + p_previous
        q_previous, q_current = q_current, a * q_current + q_previous
        if p_current * p_current - d_value * q_current * q_current == 1:
            return p_current, q_current


def _pell_power(x1: int, y1: int, d_value: int, power: int) -> tuple[int, int]:
    x, y = 1, 0
    for _ in range(power):
        x, y = x1 * x + d_value * y1 * y, x1 * y + y1 * x
    return x, y


@register_verifier
class PellEquationVerifier(L3SpecVerifierBase):
    verifier_id = "msc11_pell_equation_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "pell_equation":
            raise CandidateParseError("unexpected task_type for Pell verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        d_value = inputs.get("D")
        power = inputs.get("power")
        modulus = inputs.get("modulus")
        if (
            isinstance(d_value, bool)
            or not isinstance(d_value, int)
            or not 2 <= d_value <= 100_000
            or isinstance(power, bool)
            or not isinstance(power, int)
            or not 1 <= power <= 10
            or isinstance(modulus, bool)
            or not isinstance(modulus, int)
            or not 2 <= modulus <= 1_000_000
        ):
            raise CandidateParseError("invalid Pell inputs")
        x1, y1 = _fundamental_pell(d_value)
        x_k, y_k = _pell_power(x1, y1, d_value, power)
        solution_mod = [x_k % modulus, y_k % modulus]
        answer = {
            "fundamental": [x1, y1],
            "solution": [x_k, y_k],
            "solution_mod": solution_mod,
        }
        steps = (
            step_text("fundamental_solution", value=[x1, y1]),
            step_text("pell_power", value=power),
            step_text("solution", value=[x_k, y_k]),
            step_text("solution_mod", value=solution_mod),
        )
        return answer, steps
