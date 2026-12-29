from __future__ import annotations

import math
import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


def _power_parts(
    x: sp.Symbol,
    y: sp.Symbol,
    power: int,
) -> tuple[sp.Expr, sp.Expr]:
    real = 0
    imaginary = 0
    for index in range(power + 1):
        coefficient = math.comb(power, index) * x ** (power - index) * y**index
        if index % 4 == 0:
            real += coefficient
        elif index % 4 == 1:
            imaginary += coefficient
        elif index % 4 == 2:
            real -= coefficient
        else:
            imaginary -= coefficient
    return real, imaginary


def _real_imag_parts(
    coefficients: list[tuple[int, int]],
    x: sp.Symbol,
    y: sp.Symbol,
) -> tuple[sp.Expr, sp.Expr]:
    real_total = 0
    imaginary_total = 0
    for power, (real, imaginary) in enumerate(coefficients):
        real_part, imaginary_part = _power_parts(x, y, power)
        real_total += real * real_part - imaginary * imaginary_part
        imaginary_total += real * imaginary_part + imaginary * real_part
    return sp.expand(real_total), sp.expand(imaginary_total)


def _terms(expression: sp.Expr, x: sp.Symbol, y: sp.Symbol) -> list[list[object]]:
    polynomial = sp.Poly(sp.expand(expression), x, y)
    result = []
    for (x_power, y_power), coefficient in sorted(polynomial.terms()):
        if coefficient:
            result.append([int(coefficient), [x_power, y_power]])
    return result


def _term_text(terms: list[list[object]]) -> str:
    pieces = []
    for coefficient, powers in terms:
        x_power, y_power = powers
        factors = []
        if x_power:
            factors.append("x" if x_power == 1 else f"x^{x_power}")
        if y_power:
            factors.append("y" if y_power == 1 else f"y^{y_power}")
        body = "*".join(factors) if factors else "1"
        if abs(coefficient) != 1 or not factors:
            body = f"{abs(coefficient)}*{body}" if factors else str(abs(coefficient))
        pieces.append(body if coefficient > 0 else f"-{body}")
    if not pieces:
        return "0"
    rendered = pieces[0]
    for piece in pieces[1:]:
        rendered += f" - {piece[1:]}" if piece.startswith("-") else f" + {piece}"
    return rendered


@register_generator
class HarmonicPolynomialGenerator(L3SpecGenerator):
    generator_id = "msc31_harmonic_polynomial_v1"
    verifier_id = "msc31_harmonic_polynomial_verifier_v1"
    msc_codes = ("31A05", "31B05")
    msc_primary = "31"
    branch_name = "potential_theory"
    framing_type = "symbolic"
    structure_family = "msc31_harmonic_polynomial_family"
    seed_scope = "msc31_harmonic_polynomial_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 2 + difficulty // 2
        bound = 3 + 2 * difficulty
        coefficients = []
        for index in range(degree + 1):
            real = rng.randint(-bound, bound)
            imaginary = 0 if index == 0 else rng.randint(-bound, bound)
            if index == degree:
                real = rng.choice([value for value in range(-bound, bound + 1) if value])
            coefficients.append((real, imaginary))
        x, y = sp.symbols("x y")
        u, v = _real_imag_parts(coefficients, x, y)
        u_terms = _terms(u, x, y)
        v_terms = _terms(v, x, y)
        points = [
            [rng.randint(-bound, bound), rng.randint(-bound, bound)]
            for _ in range(1 + difficulty // 3)
        ]
        values = [int(u.subs({x: px, y: py})) for px, py in points]
        spec = {
            "spec_version": 1,
            "task_type": "harmonic_polynomial",
            "inputs": {"u_terms": u_terms, "points": points},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["laplacian", "conjugate", "values"],
            },
        }
        answer = json_answer({"laplacian": 0, "conjugate": v_terms, "values": values})
        steps = (
            step_text("laplacian", value=0),
            step_text("harmonic_conjugate", value=v_terms),
            step_text("boundary_values", value=values),
        )
        structure_key = (
            f"harmonic_polynomial:u={tuple((c, tuple(p)) for c, p in u_terms)}"
            f":points={tuple(tuple(point) for point in points)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A real harmonic polynomial u(x,y) has monomial coefficient "
            f"terms {values['u_terms']}, where each entry is "
            "[coefficient,[x_power,y_power]]. Compute its Laplacian "
            "u_xx+u_yy, its harmonic conjugate v with v_x=-u_y, v_y=u_x, "
            "and v(0,0)=0, and the values u(px,py) at "
            f"points {values['points']} in the listed order. Return a JSON "
            "object with keys laplacian (integer), conjugate (a list of "
            "[coefficient,[x_power,y_power]] terms ordered lexicographically "
            "by powers), and values (a list in point order)."
        )


@register_generator
class HarmonicPolynomialWordProblemGenerator(HarmonicPolynomialGenerator):
    generator_id = "msc31_harmonic_polynomial_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A potential-theory problem concerns the real polynomial u(x,y) "
            f"with monomial terms {values['u_terms']} (each "
            "[coefficient,[x_power,y_power]]). Find its harmonic conjugate "
            "v satisfying v_x=-u_y, v_y=u_x, and v(0,0)=0, verify the "
            "Laplacian u_xx+u_yy, and evaluate u at the ordered points "
            f"{values['points']}. Return JSON with keys laplacian, conjugate "
            "(terms [coefficient,[x_power,y_power]] in lexicographic power "
            "order), and values (in point order)."
        )
