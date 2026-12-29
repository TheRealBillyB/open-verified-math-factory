from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


def _maclaurin_coefficients(
    function: str,
    amplitude: int,
    scale: int,
    order: int,
) -> list[Fraction]:
    coefficients = []
    for power in range(order + 1):
        if function == "exp":
            value = Fraction(amplitude * scale**power, math.factorial(power))
        elif function == "sin":
            value = Fraction(
                amplitude * scale**power * (0, 1, 0, -1)[power % 4],
                math.factorial(power),
            )
        elif function == "cos":
            value = Fraction(
                amplitude * scale**power * (1, 0, -1, 0)[power % 4],
                math.factorial(power),
            )
        else:
            value = (
                Fraction(0)
                if power == 0
                else Fraction(
                    amplitude * (-1) ** (power + 1) * scale**power,
                    power,
                )
            )
        coefficients.append(value)
    return coefficients


def _poly_terms(expression: sp.Expr, *variables: sp.Symbol) -> list[list[object]]:
    polynomial = sp.Poly(sp.expand(expression), *variables)
    result = []
    for powers, coefficient in sorted(polynomial.terms()):
        if coefficient:
            rational = sp.Rational(coefficient)
            result.append([Fraction(int(rational.p), int(rational.q)), list(powers)])
    return result


def _terms_text(terms: list[list[object]]) -> list[list[object]]:
    return [[fraction_text(coefficient), list(powers)] for coefficient, powers in terms]


def _expr(terms: list[list[object]], *variables: sp.Symbol) -> sp.Expr:
    result = sp.Integer(0)
    for coefficient, powers in terms:
        if isinstance(coefficient, Fraction):
            term = sp.Rational(coefficient.numerator, coefficient.denominator)
        else:
            term = sp.Integer(int(coefficient))
        for variable, power in zip(variables, powers, strict=True):
            term *= variable**power
        result += term
    return sp.expand(result)


def _fraction(value: sp.Expr) -> Fraction:
    value = sp.simplify(value)
    return Fraction(int(value.p), int(value.q))


def _to_text(value: Fraction) -> str:
    return fraction_text(value)


@register_generator
class PartialFractionsGenerator(L3SpecGenerator):
    generator_id = "msc26_partial_fractions_v1"
    verifier_id = "msc26_partial_fractions_verifier_v1"
    msc_codes = ("26A09",)
    msc_primary = "26"
    branch_name = "calculus_integration"
    framing_type = "symbolic"
    structure_family = "msc26_partial_fractions_family"
    seed_scope = "msc26_partial_fractions_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        root_count = 2 + difficulty // 4
        bound = 5 + 5 * difficulty
        roots = sorted(
            rng.sample(
                [value for value in range(-bound, bound + 1) if value],
                k=root_count,
            )
        )
        numerator_degree = root_count - 1 + difficulty // 5
        numerator = [rng.randint(-bound, bound) for _ in range(numerator_degree + 1)]
        if numerator[-1] == 0:
            numerator[-1] = 1
        x = sp.Symbol("x")
        denominator = sp.prod(x - root for root in roots)
        numerator_expression = sum(
            coefficient * x**power for power, coefficient in enumerate(numerator)
        )
        quotient, remainder = sp.div(numerator_expression, denominator, x)
        polynomial_expression = sp.integrate(quotient, x)
        polynomial_terms = _terms_text(_poly_terms(polynomial_expression, x))
        residues: list[Fraction] = []
        log_terms = []
        for root in roots:
            residue = _fraction(remainder.subs(x, root) / sp.diff(denominator, x).subs(x, root))
            residues.append(residue)
            log_terms.append([_to_text(residue), root])
        reconstructed_derivative = sp.diff(polynomial_expression, x) + sum(
            sp.Rational(residue.numerator, residue.denominator) / (x - root)
            for residue, root in zip(residues, roots, strict=True)
        )
        derivative_matches = (
            sp.simplify(sp.cancel(reconstructed_derivative - numerator_expression / denominator))
            == 0
        )
        if not derivative_matches:
            raise ArithmeticError("partial-fraction antiderivative failed its derivative check")
        derivative_polynomial = _terms_text(_poly_terms(sp.diff(polynomial_expression, x), x))
        derivative_check = {
            "polynomial": derivative_polynomial,
            "log_terms": log_terms,
        }
        spec = {
            "spec_version": 1,
            "task_type": "partial_fractions",
            "inputs": {
                "numerator": numerator,
                "roots": roots,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["polynomial", "log_terms", "constant"],
                "polynomial_coefficients": "exact_rational_string",
                "constant": "integer",
            },
        }
        answer = json_answer(
            {
                "polynomial": polynomial_terms,
                "log_terms": log_terms,
                "constant": 0,
            }
        )
        steps = (
            step_text("polynomial_part", value=polynomial_terms),
            step_text("log_terms", value=log_terms),
            step_text(
                "derivative_check",
                value=derivative_matches,
                derivative=derivative_check,
            ),
        )
        structure_key = f"partial_fractions:numerator={tuple(numerator)}:roots={tuple(roots)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Compute the indefinite integral of a rational function with "
            f"numerator coefficients {values['numerator']} in ascending "
            "order and denominator product_(r in "
            f"{values['roots']}) (x-r). Write the antiderivative as "
            "S(x) + sum_i a_i*log|x-r_i| with zero integration constant, "
            "where S is a polynomial antiderivative of the quotient (zero for a "
            "proper fraction). Return a "
            "JSON object with keys polynomial (ascending [coefficient,[power]] "
            "terms; coefficients are exact rational strings with integers "
            "rendered without a denominator), log_terms (a list [a_i,r_i] "
            "sorted by root), and constant (the integer 0)."
        )


@register_generator
class PartialFractionsWordProblemGenerator(PartialFractionsGenerator):
    generator_id = "msc26_partial_fractions_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A symbolic integration problem has integrand P(x)/Q(x), where "
            f"P has ascending coefficients {values['numerator']} and "
            f"Q(x) = product_(r in {values['roots']})(x-r). Find its "
            "partial-fraction antiderivative S(x)+sum_i a_i*log|x-r_i| with "
            "zero constant. Return JSON with keys polynomial (ascending "
            "[coefficient,[power]] terms; coefficients are exact rational "
            "strings with integers rendered without a denominator), log_terms "
            "([a_i,r_i] sorted by root), and the integer constant=0."
        )


@register_generator
class TaylorLimitGenerator(L3SpecGenerator):
    generator_id = "msc26_taylor_limit_v1"
    verifier_id = "msc26_taylor_limit_verifier_v1"
    msc_codes = ("26A24",)
    msc_primary = "26"
    branch_name = "calculus_taylor_limits"
    framing_type = "symbolic"
    structure_family = "msc26_taylor_limit_family"
    seed_scope = "msc26_taylor_limit_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 20 + 10 * difficulty
        if difficulty <= 5:
            function = rng.choice(("exp", "sin", "cos", "log1p"))
            amplitude = rng.randint(1, bound)
            scale = rng.randint(1, bound)
            center = 0
            order = 2 + difficulty // 2
            coefficients = [
                _to_text(value)
                for value in _maclaurin_coefficients(
                    function,
                    amplitude,
                    scale,
                    order,
                )
            ]
            spec = {
                "spec_version": 1,
                "task_type": "taylor_limit",
                "inputs": {
                    "mode": "taylor",
                    "function": function,
                    "amplitude": amplitude,
                    "scale": scale,
                    "center": center,
                    "order": order,
                },
                "answer_schema": {
                    "kind": "json_object",
                    "fields": ["mode", "coefficients"],
                },
            }
            answer = json_answer({"mode": "taylor", "coefficients": coefficients})
            steps = (
                step_text(
                    "taylor_coefficients",
                    value=coefficients,
                ),
            )
        else:
            multiplicity = 1 + difficulty // 5
            x0 = rng.randint(-bound, bound)
            other = rng.randint(-bound, bound)
            if other == x0:
                other += 1
            r_coefficients = [rng.randint(-bound, bound) for _ in range(1 + difficulty // 4)]
            if r_coefficients[-1] == 0:
                r_coefficients[-1] = 1
            x = sp.Symbol("x")
            numerator = (x - x0) ** multiplicity * sum(
                coefficient * x**power for power, coefficient in enumerate(r_coefficients)
            )
            denominator = (x - x0) ** multiplicity * (x - other)
            numerator_coefficients = [
                int(numerator.expand().coeff(x, power))
                for power in range(sp.Poly(numerator, x).degree() + 1)
            ]
            denominator_coefficients = [
                int(denominator.expand().coeff(x, power))
                for power in range(sp.Poly(denominator, x).degree() + 1)
            ]
            r_at = sum(coefficient * x0**power for power, coefficient in enumerate(r_coefficients))
            limit = Fraction(r_at, x0 - other)
            spec = {
                "spec_version": 1,
                "task_type": "taylor_limit",
                "inputs": {
                    "mode": "limit",
                    "numerator": numerator_coefficients,
                    "denominator": denominator_coefficients,
                    "x0": x0,
                },
                "answer_schema": {
                    "kind": "json_object",
                    "fields": ["mode", "multiplicity", "limit"],
                },
            }
            answer = json_answer(
                {
                    "mode": "limit",
                    "multiplicity": multiplicity,
                    "limit": fraction_text(limit),
                }
            )
            steps = (
                step_text("removable_order", value=multiplicity),
                step_text("limit", value=fraction_text(limit)),
            )
        structure_key = (
            f"taylor_limit:mode={spec['inputs']['mode']}"
            f":inputs={tuple(sorted(spec['inputs'].items()))}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "taylor":
            function_text = _function_text(
                values["function"],
                values["amplitude"],
                values["scale"],
            )
            return (
                f"For f(x) = {function_text}, compute the Maclaurin polynomial "
                f"of order {values['order']} in ascending powers of x. Return "
                "a JSON object with keys mode='taylor' and coefficients (a "
                "list of exact rational strings)."
            )
        numerator = values["numerator"]
        denominator = values["denominator"]
        return (
            "A removable-singularity limit problem has numerator "
            f"coefficients {numerator} and denominator coefficients "
            f"{denominator}, both in ascending powers of x, with x0 = "
            f"{values['x0']}. Determine the order of the common zero "
            "(the number of L'Hopital applications) and the exact limit "
            "P(x)/Q(x) as x -> x0. Return a JSON object with keys "
            "mode='limit', multiplicity (integer), and limit (exact "
            "rational string)."
        )


@register_generator
class TaylorLimitWordProblemGenerator(TaylorLimitGenerator):
    generator_id = "msc26_taylor_limit_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "taylor":
            function_text = _function_text(
                values["function"],
                values["amplitude"],
                values["scale"],
            )
            return (
                "A Taylor-expansion problem uses "
                f"f(x) = {function_text}, and order {values['order']}. "
                "Compute the ascending-coefficient Maclaurin polynomial in "
                "powers of x. Return JSON with keys mode and coefficients "
                "(exact rational strings)."
            )
        return (
            "A rational limit has numerator coefficients "
            f"{values['numerator']} and denominator coefficients "
            f"{values['denominator']} in ascending powers of x. At "
            f"x0 = {values['x0']}, find the common-zero multiplicity and the "
            "removable limit. Return JSON with keys mode='limit', "
            "multiplicity, and limit (exact rational string)."
        )


def _function_text(function: str, amplitude: int, scale: int) -> str:
    if function == "exp":
        return f"{amplitude}*exp({scale}*x)"
    if function == "sin":
        return f"{amplitude}*sin({scale}*x)"
    if function == "cos":
        return f"{amplitude}*cos({scale}*x)"
    return f"{amplitude}*log(1+{scale}*x)"


def _rectangle_integral(
    terms: list[list[object]],
    x_bounds: tuple[int, int],
    y_bounds: tuple[int, int],
) -> Fraction:
    total = Fraction(0)
    for coefficient, (x_power, y_power) in terms:
        x_factor = Fraction(
            x_bounds[1] ** (x_power + 1) - x_bounds[0] ** (x_power + 1),
            x_power + 1,
        )
        y_factor = Fraction(
            y_bounds[1] ** (y_power + 1) - y_bounds[0] ** (y_power + 1),
            y_power + 1,
        )
        total += coefficient * x_factor * y_factor
    return total


@register_generator
class MultipleIntegralGenerator(L3SpecGenerator):
    generator_id = "msc26_multiple_integral_v1"
    verifier_id = "msc26_multiple_integral_verifier_v1"
    msc_codes = ("26B15",)
    msc_primary = "26"
    branch_name = "calculus_multiple_integrals"
    framing_type = "symbolic"
    structure_family = "msc26_multiple_integral_family"
    seed_scope = "msc26_multiple_integral_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 1 + difficulty // 3
        bound = 3 + 2 * difficulty
        mode = "rectangle" if difficulty <= 5 else "triangle"
        if mode == "rectangle":
            x0 = rng.randint(-bound, bound)
            x1 = x0 + rng.randint(1, bound)
            y0 = rng.randint(-bound, bound)
            y1 = y0 + rng.randint(1, bound)
            region = {"x": [x0, x1], "y": [y0, y1]}
            area = Fraction((x1 - x0) * (y1 - y0))
        else:
            base = rng.randint(1, bound)
            height = rng.randint(1, bound)
            region = {"base": base, "height": height}
            area = Fraction(base * height, 2)
        terms = []
        for total_degree in range(degree + 1):
            for x_power in range(total_degree + 1):
                y_power = total_degree - x_power
                terms.append(
                    [
                        rng.randint(-bound, bound),
                        [x_power, y_power],
                    ]
                )
        if mode == "rectangle":
            integral = _rectangle_integral(
                terms,
                (region["x"][0], region["x"][1]),
                (region["y"][0], region["y"][1]),
            )
        else:
            integral = Fraction(0)
            for coefficient, (x_power, y_power) in terms:
                integral += Fraction(
                    coefficient
                    * region["base"] ** (x_power + 1)
                    * region["height"] ** (y_power + 1)
                    * math.factorial(x_power)
                    * math.factorial(y_power),
                    math.factorial(x_power + y_power + 2),
                )
        spec = {
            "spec_version": 1,
            "task_type": "multiple_integral",
            "inputs": {"mode": mode, "region": region, "terms": terms},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["mode", "area", "integral"],
            },
        }
        answer = json_answer(
            {
                "mode": mode,
                "area": fraction_text(area),
                "integral": fraction_text(integral),
            }
        )
        steps = (
            step_text("region_area", value=fraction_text(area)),
            step_text("iterated_integral", value=fraction_text(integral)),
        )
        structure_key = (
            f"multiple_integral:mode={mode}"
            f":region={tuple(sorted(region.items()))}"
            f":terms={tuple((c, tuple(p)) for c, p in terms)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "rectangle":
            region_text = (
                "the rectangle ["
                f"{values['region']['x'][0]},{values['region']['x'][1]}] x ["
                f"{values['region']['y'][0]},{values['region']['y'][1]}]"
            )
        else:
            region_text = (
                "the triangle with vertices (0,0), "
                f"({values['region']['base']},0), and "
                f"(0,{values['region']['height']})"
            )
        return (
            f"Integrate the polynomial with monomial terms {values['terms']} "
            f"(each [coefficient,[x_power,y_power]]) over {region_text}. "
            "Compute the region area and the exact double integral. Return a "
            "JSON object with keys mode, area, and integral, all exact "
            "rationals."
        )


@register_generator
class MultipleIntegralWordProblemGenerator(MultipleIntegralGenerator):
    generator_id = "msc26_multiple_integral_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "rectangle":
            region_text = (
                "the rectangle ["
                f"{values['region']['x'][0]},{values['region']['x'][1]}] x ["
                f"{values['region']['y'][0]},{values['region']['y'][1]}]"
            )
        else:
            region_text = (
                "the triangle with vertices (0,0), "
                f"({values['region']['base']},0), and "
                f"(0,{values['region']['height']})"
            )
        return (
            "An exact multiple-integral problem uses polynomial terms "
            f"{values['terms']} over {region_text}. Find the area and the "
            "double integral. Return JSON with keys mode, area, and integral, "
            "using exact rational strings."
        )


def _green_line_integral(
    p_terms: list[list[object]],
    q_terms: list[list[object]],
    x_bounds: tuple[int, int],
    y_bounds: tuple[int, int],
) -> Fraction:
    a, b = x_bounds
    c, d = y_bounds
    total = Fraction(0)
    for coefficient, (x_power, y_power) in p_terms:
        total += coefficient * (
            Fraction(b ** (x_power + 1) - a ** (x_power + 1), x_power + 1) * c**y_power
            - Fraction(b ** (x_power + 1) - a ** (x_power + 1), x_power + 1) * d**y_power
        )
    for coefficient, (x_power, y_power) in q_terms:
        total += coefficient * (
            b**x_power * Fraction(d ** (y_power + 1) - c ** (y_power + 1), y_power + 1)
            - a**x_power * Fraction(d ** (y_power + 1) - c ** (y_power + 1), y_power + 1)
        )
    return total


def _derivative_terms(
    terms: list[list[object]],
    variable: int,
) -> list[list[object]]:
    result = []
    for coefficient, powers in terms:
        if powers[variable] == 0:
            continue
        new_powers = list(powers)
        new_powers[variable] -= 1
        result.append([coefficient * powers[variable], new_powers])
    return result


@register_generator
class GreenFluxIntegralGenerator(L3SpecGenerator):
    generator_id = "msc26_green_flux_v1"
    verifier_id = "msc26_green_flux_verifier_v1"
    msc_codes = ("26B20",)
    msc_primary = "26"
    branch_name = "calculus_line_surface_integrals"
    framing_type = "symbolic"
    structure_family = "msc26_green_flux_family"
    seed_scope = "msc26_green_flux_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 1 + difficulty // 3
        bound = 3 + 2 * difficulty
        x0 = rng.randint(-bound, bound)
        x1 = x0 + rng.randint(1, bound)
        y0 = rng.randint(-bound, bound)
        y1 = y0 + rng.randint(1, bound)
        p_terms = []
        q_terms = []
        g_terms = []
        for total_degree in range(degree + 1):
            for x_power in range(total_degree + 1):
                y_power = total_degree - x_power
                p_terms.append([rng.randint(-bound, bound), [x_power, y_power]])
                q_terms.append([rng.randint(-bound, bound), [x_power, y_power]])
                g_terms.append([rng.randint(-bound, bound), [x_power, y_power]])
        line_integral = _green_line_integral(
            p_terms,
            q_terms,
            (x0, x1),
            (y0, y1),
        )
        q_x = _derivative_terms(q_terms, 0)
        p_y = _derivative_terms(p_terms, 1)
        curl_terms = [[coefficient, list(powers)] for coefficient, powers in q_x] + [
            [-coefficient, list(powers)] for coefficient, powers in p_y
        ]
        green_integral = _rectangle_integral(
            curl_terms,
            (x0, x1),
            (y0, y1),
        )
        surface_flux = _rectangle_integral(g_terms, (x0, x1), (y0, y1))
        spec = {
            "spec_version": 1,
            "task_type": "green_flux",
            "inputs": {
                "P": p_terms,
                "Q": q_terms,
                "G3": g_terms,
                "x": [x0, x1],
                "y": [y0, y1],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "line_integral",
                    "green_area_integral",
                    "surface_flux",
                ],
            },
        }
        answer = json_answer(
            {
                "line_integral": fraction_text(line_integral),
                "green_area_integral": fraction_text(green_integral),
                "surface_flux": fraction_text(surface_flux),
            }
        )
        steps = (
            step_text("line_integral", value=fraction_text(line_integral)),
            step_text(
                "green_area_integral",
                value=fraction_text(green_integral),
            ),
            step_text("surface_flux", value=fraction_text(surface_flux)),
        )
        structure_key = (
            f"green_flux:P={tuple((c, tuple(p)) for c, p in p_terms)}"
            f":Q={tuple((c, tuple(p)) for c, p in q_terms)}"
            f":G3={tuple((c, tuple(p)) for c, p in g_terms)}"
            f":x={x0, x1}:y={y0, y1}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Let F = (P,Q) be the planar polynomial vector field with "
            f"P terms {values['P']} and Q terms {values['Q']} "
            "([coefficient,[x_power,y_power]]). For the counterclockwise "
            "boundary of the rectangle "
            f"[{values['x'][0]},{values['x'][1]}] x "
            f"[{values['y'][0]},{values['y'][1]}], compute the line integral "
            "oint P dx + Q dy and the Green area integral of Q_x-P_y. Also "
            "compute the upward flux through the same rectangle in z=0 of "
            f"the 3D field component G_3 with terms {values['G3']}. Return a "
            "JSON object with keys line_integral, green_area_integral, and "
            "surface_flux, all exact rationals."
        )


@register_generator
class GreenFluxIntegralWordProblemGenerator(GreenFluxIntegralGenerator):
    generator_id = "msc26_green_flux_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A vector-calculus problem uses planar field components "
            f"P = {values['P']}, Q = {values['Q']} and surface component "
            f"G_3 = {values['G3']}, with terms [coefficient,[x_power,"
            "y_power]]. The rectangle "
            f"[{values['x'][0]},{values['x'][1]}] x "
            f"[{values['y'][0]},{values['y'][1]}] is traversed "
            "counterclockwise for the line integral and has upward normal "
            "for flux. Compute oint P dx+Q dy, the Green area integral of "
            "Q_x-P_y, and the upward flux of G_3. Return JSON with keys "
            "line_integral, green_area_integral, and surface_flux."
        )
