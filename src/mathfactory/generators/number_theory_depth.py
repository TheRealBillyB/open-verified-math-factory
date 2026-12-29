from __future__ import annotations

import math
import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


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


@register_generator
class LinearDiophantineGenerator(L3SpecGenerator):
    generator_id = "msc11_linear_diophantine_v1"
    verifier_id = "msc11_linear_diophantine_verifier_v1"
    msc_codes = ("11A05",)
    msc_primary = "11"
    branch_name = "number_theory_diophantine"
    framing_type = "symbolic"
    structure_family = "msc11_linear_diophantine_family"
    seed_scope = "msc11_linear_diophantine_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 10 + 5 * difficulty
        a = rng.randint(-bound, bound)
        b = rng.randint(-bound, bound)
        if a == 0 and b == 0:
            a = 1
        c = rng.randint(-bound, bound)
        divisor, x0, y0, step_x, step_y = _canonical_diophantine(a, b, c)
        solvable = divisor != 0 and c % divisor == 0
        spec = {
            "spec_version": 1,
            "task_type": "linear_diophantine",
            "inputs": {"a": a, "b": b, "c": c},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "solvable",
                    "gcd",
                    "x0",
                    "y0",
                    "step_x",
                    "step_y",
                ],
            },
        }
        answer = json_answer(
            {
                "solvable": solvable,
                "gcd": divisor,
                "x0": x0,
                "y0": y0,
                "step_x": step_x,
                "step_y": step_y,
            }
        )
        steps = (
            step_text("gcd", value=divisor),
            step_text("particular_solution", value=[x0, y0]),
            step_text("general_solution_step", value=[step_x, step_y]),
        )
        structure_key = f"linear_diophantine:a={a}:b={b}:c={c}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Solve the linear Diophantine equation {values['a']}*x + "
            f"{values['b']}*y = {values['c']} over the integers. Let "
            "d = gcd(a,b), the nonnegative greatest common divisor. If d does "
            "not divide c, report solvable=false, keep gcd equal to the actual "
            "value d, and set only x0=0, y0=0, step_x=0, and step_y=0 as zero "
            "placeholders. Otherwise return the non-negative gcd d, a "
            "particular solution (x0,y0), and a step (step_x,step_y) so all "
            "solutions are (x,y)=(x0,y0)+t*(step_x,step_y). If b != 0, choose "
            "the unique x0 with 0 <= x0 < |b/d|; if b = 0, choose y0 = 0. "
            "Return a JSON object with keys solvable, gcd, x0, y0, step_x, and "
            "step_y; solvable is boolean and the other five values are integers."
        )


@register_generator
class LinearDiophantineWordProblemGenerator(LinearDiophantineGenerator):
    generator_id = "msc11_linear_diophantine_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "An integer-combination problem asks for all (x,y) satisfying "
            f"{values['a']}*x + {values['b']}*y = {values['c']}. Compute "
            "d = gcd(a,b), the nonnegative greatest common divisor, decide "
            "solvability, and give a particular solution plus a step vector "
            "generating every solution. If d does not divide c, return "
            "solvable=false, keep gcd equal to the actual value d, and set "
            "only x0=0, y0=0, step_x=0, and step_y=0 as zero placeholders; "
            "otherwise choose 0 <= x0 < |b/d| when b != 0, and y0 = 0 when "
            "b = 0. Return JSON with keys solvable, gcd, x0, y0, step_x, and "
            "step_y; solvable is boolean and the other five values are integers."
        )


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


def _prime_roots(prime: int, value: int) -> list[int]:
    residue = value % prime
    return [candidate for candidate in range(prime) if candidate * candidate % prime == residue]


@register_generator
class QuadraticResidueGenerator(L3SpecGenerator):
    generator_id = "msc11_quadratic_residue_v1"
    verifier_id = "msc11_quadratic_residue_verifier_v1"
    msc_codes = ("11A15",)
    msc_primary = "11"
    branch_name = "number_theory_residues"
    framing_type = "symbolic"
    structure_family = "msc11_quadratic_residue_family"
    seed_scope = "msc11_quadratic_residue_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = "legendre" if difficulty <= 5 else "jacobi"
        bound = 10_000 + 1000 * difficulty
        value = rng.randint(-bound, bound)
        if mode == "legendre":
            prime = int(sp.nextprime(rng.randint(3, 10 + 10 * difficulty)))
            if prime > MAX_RESIDUE_MODULUS:
                raise ValueError("Legendre modulus exceeds the practical bound")
            modulus = prime
            jacobi = pow(value % prime, (prime - 1) // 2, prime)
            if jacobi == prime - 1:
                jacobi = -1
            roots = _prime_roots(prime, value)
            gcd = math.gcd(value, prime)
        else:
            modulus_stop = min(20 + 20 * difficulty, MAX_RESIDUE_MODULUS + 1)
            while True:
                modulus = rng.randrange(9, modulus_stop, 2)
                if _is_odd_composite(modulus):
                    break
            jacobi = _jacobi(value, modulus)
            roots = []
            gcd = math.gcd(value, modulus)
        is_residue = jacobi == 1 if mode == "legendre" else False
        spec = {
            "spec_version": 1,
            "task_type": "quadratic_residue",
            "inputs": {"mode": mode, "modulus": modulus, "value": value},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["jacobi", "gcd", "is_residue", "roots"],
            },
        }
        answer = json_answer(
            {
                "jacobi": jacobi,
                "gcd": gcd,
                "is_residue": is_residue,
                "roots": roots,
            }
        )
        steps = (
            step_text("jacobi_symbol", value=jacobi),
            step_text("gcd", value=gcd),
            step_text(
                "residue_test",
                is_residue=is_residue,
                roots=roots,
            ),
        )
        structure_key = f"quadratic_residue:mode={mode}:n={modulus}:a={value}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "legendre":
            task = (
                f"For the odd prime p = {values['modulus']} and integer "
                f"a = {values['value']}, compute the Legendre/Jacobi symbol "
                "(a/p), the gcd(a,p), whether a is a quadratic residue modulo "
                "p, and all roots x in [0,p-1] with x^2 = a (mod p). In "
                "Legendre mode use the standard convention "
                "is_residue = (jacobi == 1), independent of the separately "
                "returned roots. In particular, if p divides a, jacobi=0 and "
                "is_residue=false even though roots=[0]; return all roots."
            )
        else:
            task = (
                f"For the odd composite modulus n = {values['modulus']} and "
                f"integer a = {values['value']}, compute the Jacobi symbol "
                "(a/n) and gcd(a,n). Use the convention (a/n) in {-1,0,1}. "
                "Do not enumerate square roots: is_residue=false and roots=[] "
                "are fixed placeholders, not an assertion that a has no square "
                "root modulo n."
            )
        return (
            f"{task} Return a JSON object with keys jacobi, gcd, is_residue "
            "(boolean), and roots (a sorted list, empty for the composite "
            "Jacobi task). For Legendre mode, is_residue=(jacobi == 1); for "
            "composite Jacobi mode, is_residue=false and roots=[] are "
            "placeholders only."
        )


@register_generator
class QuadraticResidueWordProblemGenerator(QuadraticResidueGenerator):
    generator_id = "msc11_quadratic_residue_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "legendre":
            task = (
                f"A prime-field residue problem uses p = {values['modulus']} "
                f"and a = {values['value']}. Find the Legendre symbol, "
                "gcd(a,p), whether a is a square modulo p, and all square "
                "roots in [0,p-1]. In Legendre mode use the standard "
                "convention is_residue = (jacobi == 1), independent of the "
                "separately returned roots. If p divides a, jacobi=0 and "
                "is_residue=false even though roots=[0]; still return all roots."
            )
        else:
            task = (
                f"A Jacobi-symbol calculation uses odd composite n = "
                f"{values['modulus']} and a = {values['value']}. Find (a/n) "
                "and gcd(a,n). Do not enumerate square roots: "
                "is_residue=false and roots=[] are fixed placeholders, not a "
                "claim that a has no square root modulo n."
            )
        return (
            f"{task} Return JSON with keys jacobi, gcd, is_residue, and roots "
            "(sorted; empty for the composite task). For Legendre mode, "
            "is_residue=(jacobi == 1); for composite Jacobi mode, "
            "is_residue=false and roots=[] are placeholders only."
        )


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


@register_generator
class ArithmeticFunctionsGenerator(L3SpecGenerator):
    generator_id = "msc11_arithmetic_functions_v1"
    verifier_id = "msc11_arithmetic_functions_verifier_v1"
    msc_codes = ("11A25",)
    msc_primary = "11"
    branch_name = "number_theory_arithmetic_functions"
    framing_type = "symbolic"
    structure_family = "msc11_arithmetic_functions_family"
    seed_scope = "msc11_arithmetic_functions_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        primes = (2, 3, 5, 7, 11, 13)
        factor_count = 2 + difficulty // 4
        while True:
            chosen = rng.sample(primes, k=min(factor_count, len(primes)))
            value = 1
            for prime in chosen:
                value *= prime ** rng.randint(1, 1 + difficulty // 3)
            if value <= 100_000:
                break
        divisors = _divisors(value)
        bound = 5 + 5 * difficulty
        f_values = {divisor: rng.randint(-bound, bound) for divisor in divisors}
        sums = []
        for divisor in divisors:
            sums.append(
                [
                    divisor,
                    sum(f_values[other] for other in divisors if divisor % other == 0),
                ]
            )
        factors = _factorize(value)
        phi = value
        sigma = 1
        tau = 1
        for prime, exponent in factors.items():
            phi = phi // prime * (prime - 1)
            sigma *= (prime ** (exponent + 1) - 1) // (prime - 1)
            tau *= exponent + 1
        inversion = [f_values[divisor] for divisor in divisors]
        spec = {
            "spec_version": 1,
            "task_type": "arithmetic_functions",
            "inputs": {"n": value, "divisor_sums": sums},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["phi", "sigma", "tau", "mobius_inversion"],
            },
        }
        answer = json_answer(
            {
                "phi": phi,
                "sigma": sigma,
                "tau": tau,
                "mobius_inversion": inversion,
            }
        )
        steps = (
            step_text(
                "arithmetic_functions",
                phi=phi,
                sigma=sigma,
                tau=tau,
            ),
            step_text("mobius_inversion", value=inversion),
        )
        structure_key = (
            f"arithmetic_functions:n={value}:sums={tuple((d, total) for d, total in sums)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"For n = {values['n']}, compute phi(n), sigma(n), tau(n), and the "
            "Möbius inversion of a divisor-sum function. The supplied table "
            f"[d,F(d)] is {values['divisor_sums']}, where F(d) = sum_(e|d) "
            "f(e) and d ranges over all positive divisors of n. Recover "
            "f(d) = sum_(e|d) mu(d/e) F(e) for every divisor d in increasing "
            "order. Return a JSON object with keys phi, sigma, tau, and "
            "mobius_inversion (the list of f(d) values in increasing divisor "
            "order)."
        )


@register_generator
class ArithmeticFunctionsWordProblemGenerator(ArithmeticFunctionsGenerator):
    generator_id = "msc11_arithmetic_functions_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "An arithmetic-function problem uses n = "
            f"{values['n']} and divisor-sum table {values['divisor_sums']}. "
            "Compute phi(n), sigma(n), tau(n), and recover f(d) by Möbius "
            "inversion f(d) = sum_(e|d) mu(d/e)F(e) for every divisor d of "
            "n. Return JSON with keys phi, sigma, tau, and mobius_inversion "
            "(f(d) in increasing divisor order)."
        )


def _fundamental_pell(d_value: int) -> tuple[int, int]:
    a0 = math.isqrt(d_value)
    if a0 * a0 == d_value:
        raise ValueError("D must be nonsquare")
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


@register_generator
class PellEquationGenerator(L3SpecGenerator):
    generator_id = "msc11_pell_equation_v1"
    verifier_id = "msc11_pell_equation_verifier_v1"
    msc_codes = ("11D09",)
    msc_primary = "11"
    branch_name = "number_theory_pell"
    framing_type = "symbolic"
    structure_family = "msc11_pell_equation_family"
    seed_scope = "msc11_pell_equation_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        upper = 500 + 100 * difficulty
        d_value = rng.randint(2, upper)
        while math.isqrt(d_value) ** 2 == d_value:
            d_value += 1
        power = rng.randint(1, 2 + difficulty // 2)
        modulus = rng.randint(2, 100 + 50 * difficulty)
        x1, y1 = _fundamental_pell(d_value)
        x_k, y_k = _pell_power(x1, y1, d_value, power)
        solution_mod = [x_k % modulus, y_k % modulus]
        spec = {
            "spec_version": 1,
            "task_type": "pell_equation",
            "inputs": {"D": d_value, "power": power, "modulus": modulus},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["fundamental", "solution", "solution_mod"],
            },
        }
        answer = json_answer(
            {
                "fundamental": [x1, y1],
                "solution": [x_k, y_k],
                "solution_mod": solution_mod,
            }
        )
        steps = (
            step_text("fundamental_solution", value=[x1, y1]),
            step_text("pell_power", value=power),
            step_text("solution", value=[x_k, y_k]),
            step_text("solution_mod", value=solution_mod),
        )
        structure_key = f"pell:D={d_value}:power={power}:modulus={modulus}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"For the Pell equation x^2 - {values['D']}*y^2 = 1, find the "
            "fundamental positive solution (x_1,y_1) and the solution "
            f"(x_k,y_k) obtained from (x_1+y_1*sqrt(D))^k with k = "
            f"{values['power']}. Also reduce the k-th solution modulo "
            f"m = {values['modulus']}. Return a JSON object with keys "
            "fundamental, solution, and solution_mod, each a two-element "
            "list of integers."
        )


@register_generator
class PellEquationWordProblemGenerator(PellEquationGenerator):
    generator_id = "msc11_pell_equation_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"A Pell-equation problem has x^2 - {values['D']}*y^2 = 1 and "
            f"power k = {values['power']}. Find the fundamental positive "
            "solution and the k-th solution generated by "
            "(x_1+y_1*sqrt(D))^k, and reduce the k-th solution modulo "
            f"m = {values['modulus']}. Return JSON with keys fundamental, "
            "solution, and solution_mod, each [x,y]."
        )
