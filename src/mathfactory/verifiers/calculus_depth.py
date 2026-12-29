from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text

_MAX_POLYNOMIAL_COEFFICIENTS = 64


def _fraction(value: sp.Expr) -> Fraction:
    value = sp.simplify(value)
    return Fraction(int(value.p), int(value.q))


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


def _antiderivative_derivative_matches(
    polynomial_expression: sp.Expr,
    residues: list[Fraction],
    roots: list[int],
    numerator_expression: sp.Expr,
    denominator: sp.Expr,
    x: sp.Symbol,
) -> bool:
    reconstructed_derivative = sp.diff(polynomial_expression, x) + sum(
        sp.Rational(residue.numerator, residue.denominator) / (x - root)
        for residue, root in zip(residues, roots, strict=True)
    )
    difference = sp.cancel(reconstructed_derivative - numerator_expression / denominator)
    return sp.simplify(difference) == 0


@register_verifier
class PartialFractionsVerifier(L3SpecVerifierBase):
    verifier_id = "msc26_partial_fractions_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "partial_fractions":
            raise CandidateParseError("unexpected task_type for partial fractions")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        numerator = inputs.get("numerator")
        roots = inputs.get("roots")
        if (
            not isinstance(numerator, list)
            or not numerator
            or len(numerator) > _MAX_POLYNOMIAL_COEFFICIENTS
            or any(isinstance(value, bool) or not isinstance(value, int) for value in numerator)
            or not isinstance(roots, list)
            or not 1 <= len(roots) <= 6
            or any(isinstance(value, bool) or not isinstance(value, int) for value in roots)
            or roots != sorted(set(roots))
        ):
            raise CandidateParseError("invalid rational-function inputs")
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
            log_terms.append([fraction_text(residue), root])
        derivative_matches = _antiderivative_derivative_matches(
            polynomial_expression,
            residues,
            roots,
            numerator_expression,
            denominator,
            x,
        )
        if not derivative_matches:
            raise CandidateParseError("partial-fraction antiderivative failed its derivative check")
        derivative_polynomial = _terms_text(_poly_terms(sp.diff(polynomial_expression, x), x))
        derivative_check = {
            "polynomial": derivative_polynomial,
            "log_terms": log_terms,
        }
        answer = {
            "polynomial": polynomial_terms,
            "log_terms": log_terms,
            "constant": 0,
        }
        steps = (
            step_text("polynomial_part", value=polynomial_terms),
            step_text("log_terms", value=log_terms),
            step_text(
                "derivative_check",
                value=derivative_matches,
                derivative=derivative_check,
            ),
        )
        return answer, steps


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
        elif function == "log1p":
            value = (
                Fraction(0)
                if power == 0
                else Fraction(
                    amplitude * (-1) ** (power + 1) * scale**power,
                    power,
                )
            )
        else:
            raise CandidateParseError("unsupported Maclaurin function")
        coefficients.append(value)
    return coefficients


def _multiplicity(polynomial: sp.Expr, x: sp.Symbol, point: int) -> int:
    count = 0
    current = sp.expand(polynomial)
    if current.is_zero:
        raise CandidateParseError("cannot compute the multiplicity of the zero polynomial")
    while sp.simplify(current.subs(x, point)) == 0:
        quotient, remainder = sp.div(current, x - point, x)
        if remainder != 0:
            break
        current = quotient
        count += 1
    return count


@register_verifier
class TaylorLimitVerifier(L3SpecVerifierBase):
    verifier_id = "msc26_taylor_limit_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "taylor_limit":
            raise CandidateParseError("unexpected task_type for Taylor/limit verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "taylor":
            function = inputs.get("function")
            amplitude = inputs.get("amplitude")
            scale = inputs.get("scale")
            center = inputs.get("center")
            order = inputs.get("order")
            if (
                function not in {"exp", "sin", "cos", "log1p"}
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (amplitude, scale, center, order)
                )
                or center != 0
                or not 1 <= order <= 12
            ):
                raise CandidateParseError("invalid Maclaurin inputs")
            coefficients = [
                fraction_text(value)
                for value in _maclaurin_coefficients(
                    function,
                    amplitude,
                    scale,
                    order,
                )
            ]
            answer = {"mode": "taylor", "coefficients": coefficients}
            steps = (step_text("taylor_coefficients", value=coefficients),)
            return answer, steps
        if mode == "limit":
            numerator = inputs.get("numerator")
            denominator = inputs.get("denominator")
            x0 = inputs.get("x0")
            if (
                not isinstance(numerator, list)
                or not numerator
                or len(numerator) > _MAX_POLYNOMIAL_COEFFICIENTS
                or any(isinstance(value, bool) or not isinstance(value, int) for value in numerator)
                or not isinstance(denominator, list)
                or not denominator
                or len(denominator) > _MAX_POLYNOMIAL_COEFFICIENTS
                or any(
                    isinstance(value, bool) or not isinstance(value, int) for value in denominator
                )
                or isinstance(x0, bool)
                or not isinstance(x0, int)
            ):
                raise CandidateParseError("invalid limit inputs")
            if not any(numerator) or not any(denominator):
                raise CandidateParseError(
                    "limit numerator and denominator must be nonzero polynomials"
                )
            x = sp.Symbol("x")
            numerator_expression = sum(
                coefficient * x**power for power, coefficient in enumerate(numerator)
            )
            denominator_expression = sum(
                coefficient * x**power for power, coefficient in enumerate(denominator)
            )
            multiplicity = min(
                _multiplicity(numerator_expression, x, x0),
                _multiplicity(denominator_expression, x, x0),
            )
            if multiplicity == 0:
                raise CandidateParseError("expression has no removable singularity")
            limit = sp.limit(numerator_expression / denominator_expression, x, x0)
            answer = {
                "mode": "limit",
                "multiplicity": multiplicity,
                "limit": fraction_text(_fraction(limit)),
            }
            steps = (
                step_text("removable_order", value=multiplicity),
                step_text("limit", value=fraction_text(_fraction(limit))),
            )
            return answer, steps
        raise CandidateParseError("unsupported Taylor/limit mode")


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


@register_verifier
class MultipleIntegralVerifier(L3SpecVerifierBase):
    verifier_id = "msc26_multiple_integral_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "multiple_integral":
            raise CandidateParseError("unexpected task_type for integral verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        region = inputs.get("region")
        terms = inputs.get("terms")
        if (
            mode not in {"rectangle", "triangle"}
            or not isinstance(region, dict)
            or not isinstance(terms, list)
            or any(
                not isinstance(term, list)
                or len(term) != 2
                or isinstance(term[0], bool)
                or not isinstance(term[0], int)
                or not isinstance(term[1], list)
                or len(term[1]) != 2
                or any(
                    isinstance(power, bool) or not isinstance(power, int) or power < 0
                    for power in term[1]
                )
                for term in terms
            )
        ):
            raise CandidateParseError("invalid multiple-integral inputs")
        if mode == "rectangle":
            x_bounds = region.get("x")
            y_bounds = region.get("y")
            if (
                not isinstance(x_bounds, list)
                or len(x_bounds) != 2
                or not isinstance(y_bounds, list)
                or len(y_bounds) != 2
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in [*x_bounds, *y_bounds]
                )
                or x_bounds[0] >= x_bounds[1]
                or y_bounds[0] >= y_bounds[1]
            ):
                raise CandidateParseError("invalid rectangle")
            area = Fraction((x_bounds[1] - x_bounds[0]) * (y_bounds[1] - y_bounds[0]))
            integral = _rectangle_integral(
                terms,
                (x_bounds[0], x_bounds[1]),
                (y_bounds[0], y_bounds[1]),
            )
        else:
            base = region.get("base")
            height = region.get("height")
            if (
                isinstance(base, bool)
                or not isinstance(base, int)
                or base <= 0
                or isinstance(height, bool)
                or not isinstance(height, int)
                or height <= 0
            ):
                raise CandidateParseError("invalid triangle")
            area = Fraction(base * height, 2)
            integral = Fraction(0)
            for coefficient, (x_power, y_power) in terms:
                integral += Fraction(
                    coefficient
                    * base ** (x_power + 1)
                    * height ** (y_power + 1)
                    * math.factorial(x_power)
                    * math.factorial(y_power),
                    math.factorial(x_power + y_power + 2),
                )
        answer = {
            "mode": mode,
            "area": fraction_text(area),
            "integral": fraction_text(integral),
        }
        steps = (
            step_text("region_area", value=fraction_text(area)),
            step_text("iterated_integral", value=fraction_text(integral)),
        )
        return answer, steps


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


@register_verifier
class GreenFluxIntegralVerifier(L3SpecVerifierBase):
    verifier_id = "msc26_green_flux_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "green_flux":
            raise CandidateParseError("unexpected task_type for vector integral")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        p_terms = inputs.get("P")
        q_terms = inputs.get("Q")
        g_terms = inputs.get("G3")
        x_bounds = inputs.get("x")
        y_bounds = inputs.get("y")
        if (
            not all(isinstance(value, list) for value in (p_terms, q_terms, g_terms))
            or not isinstance(x_bounds, list)
            or len(x_bounds) != 2
            or not isinstance(y_bounds, list)
            or len(y_bounds) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in [*x_bounds, *y_bounds]
            )
            or x_bounds[0] >= x_bounds[1]
            or y_bounds[0] >= y_bounds[1]
        ):
            raise CandidateParseError("invalid vector-integral inputs")
        for terms in (p_terms, q_terms, g_terms):
            for term in terms:
                if (
                    not isinstance(term, list)
                    or len(term) != 2
                    or isinstance(term[0], bool)
                    or not isinstance(term[0], int)
                    or not isinstance(term[1], list)
                    or len(term[1]) != 2
                    or any(
                        isinstance(power, bool) or not isinstance(power, int) or power < 0
                        for power in term[1]
                    )
                ):
                    raise CandidateParseError("invalid vector-field term")
        line_integral = _green_line_integral(
            p_terms,
            q_terms,
            (x_bounds[0], x_bounds[1]),
            (y_bounds[0], y_bounds[1]),
        )
        q_x = _derivative_terms(q_terms, 0)
        p_y = _derivative_terms(p_terms, 1)
        curl_terms = [[coefficient, list(powers)] for coefficient, powers in q_x] + [
            [-coefficient, list(powers)] for coefficient, powers in p_y
        ]
        green_integral = _rectangle_integral(
            curl_terms,
            (x_bounds[0], x_bounds[1]),
            (y_bounds[0], y_bounds[1]),
        )
        surface_flux = _rectangle_integral(
            g_terms,
            (x_bounds[0], x_bounds[1]),
            (y_bounds[0], y_bounds[1]),
        )
        answer = {
            "line_integral": fraction_text(line_integral),
            "green_area_integral": fraction_text(green_integral),
            "surface_flux": fraction_text(surface_flux),
        }
        steps = (
            step_text("line_integral", value=fraction_text(line_integral)),
            step_text(
                "green_area_integral",
                value=fraction_text(green_integral),
            ),
            step_text("surface_flux", value=fraction_text(surface_flux)),
        )
        return answer, steps
