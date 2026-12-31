from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def _matrix_text(numerator: list[list[int]], scale: int) -> str:
    return (
        "["
        + ", ".join(
            "[" + ", ".join(fraction_text(Fraction(value, scale)) for value in row) + "]"
            for row in numerator
        )
        + "]"
    )


@register_generator
class MatrixSchurStabilityGenerator(L2SpecGenerator):
    generator_id = "msc15_37_matrix_schur_stability_v1"
    verifier_id = "msc15_37_matrix_schur_stability_verifier_v1"
    msc_codes = ("15A18", "37C75")
    msc_primary = "37"
    branch_name = "linear_algebra_dynamics_bridge"
    framing_type = "symbolic"
    structure_family = "msc15_37_matrix_schur_stability_family"
    seed_scope = "msc15_37_matrix_schur_stability_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 1 + difficulty // 2
        if difficulty <= 3:
            matrix_kind = "triangular"
        elif difficulty <= 7:
            matrix_kind = "general"
        else:
            matrix_kind = "symmetric"
        numerator = [[rng.randint(-bound, bound) for _ in range(2)] for _ in range(2)]
        if matrix_kind == "triangular":
            numerator[1][0] = 0
        elif matrix_kind == "symmetric":
            numerator[1][0] = numerator[0][1]
        scale = rng.randint(1, 2 * bound + 2)
        trace = Fraction(numerator[0][0] + numerator[1][1], scale)
        determinant = Fraction(
            numerator[0][0] * numerator[1][1] - numerator[0][1] * numerator[1][0],
            scale * scale,
        )
        stable = abs(determinant) < 1 and abs(trace) < 1 + determinant
        spec = {
            "spec_version": 1,
            "task_type": "matrix_schur_stability",
            "inputs": {
                "numerator_matrix": numerator,
                "scale": scale,
                "matrix_kind": matrix_kind,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["trace", "determinant", "schur_stable"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {
                "trace": fraction_text(trace),
                "determinant": fraction_text(determinant),
                "schur_stable": stable,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"schur_stability:matrix={tuple(tuple(row) for row in numerator)}:scale={scale}"
        )
        steps = (
            step_text(
                "scaled_matrix",
                numerator_matrix=numerator,
                scale=scale,
                matrix=[
                    [fraction_text(Fraction(value, scale)) for value in row] for row in numerator
                ],
            ),
            step_text(
                "trace_determinant",
                trace=fraction_text(trace),
                determinant=fraction_text(determinant),
            ),
            step_text(
                "schur_classification",
                discriminant=fraction_text(trace * trace - 4 * determinant),
                schur_stable=stable,
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        numerator = values["numerator_matrix"]
        scale = values["scale"]
        matrix = _matrix_text(numerator, scale)
        return (
            "For the discrete-time linear system x_(k+1) = A x_k with "
            f"A = {matrix}, determine whether every eigenvalue satisfies "
            "|lambda| < 1 (Schur stability). Return a JSON object with keys "
            "trace (exact rational), determinant (exact rational), and "
            "schur_stable (true/false)."
        )


@register_generator
class MatrixSchurStabilityWordProblemGenerator(MatrixSchurStabilityGenerator):
    generator_id = "msc15_37_matrix_schur_stability_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        numerator = values["numerator_matrix"]
        scale = values["scale"]
        matrix = _matrix_text(numerator, scale)
        return (
            "A two-component state evolves by the discrete update "
            f"x_(k+1) = A x_k, where A = {matrix}. Decide whether the origin "
            "is asymptotically stable, meaning every eigenvalue of A lies "
            "strictly inside the unit circle. Return JSON with keys trace, "
            "determinant, and schur_stable (true/false), with exact rational "
            "trace and determinant."
        )


def _legendre_moment(power: int) -> Fraction:
    if power % 2:
        return Fraction(0)
    return Fraction(2, power + 1)


def _legendre_polynomials(degree: int) -> list[sp.Expr]:
    x = sp.Symbol("x")
    polynomials = [sp.Integer(1), x]
    for order in range(1, degree):
        polynomials.append(
            sp.expand(
                ((2 * order + 1) * x * polynomials[order] - order * polynomials[order - 1])
                / (order + 1)
            )
        )
    return polynomials[: degree + 1]


def _monomial_coefficients(expression: sp.Expr, degree: int) -> list[Fraction]:
    x = sp.Symbol("x")
    polynomial = sp.Poly(sp.expand(expression), x)
    return [
        Fraction(
            int(sp.Rational(polynomial.coeff_monomial(x**power)).p),
            int(sp.Rational(polynomial.coeff_monomial(x**power)).q),
        )
        for power in range(degree + 1)
    ]


def _polynomial_moment(expression: sp.Expr) -> Fraction:
    x = sp.Symbol("x")
    polynomial = sp.Poly(sp.expand(expression), x)
    total = Fraction(0)
    for power in range(polynomial.degree() + 1):
        coefficient = sp.Rational(polynomial.coeff_monomial(x**power))
        total += Fraction(int(coefficient.p), int(coefficient.q)) * _legendre_moment(power)
    return total


@register_generator
class LegendreProjectionGenerator(L2SpecGenerator):
    generator_id = "msc33_46_legendre_projection_v1"
    verifier_id = "msc33_46_legendre_projection_verifier_v1"
    msc_codes = ("33C45", "46C05")
    msc_primary = "46"
    branch_name = "special_functions_functional_bridge"
    framing_type = "symbolic"
    structure_family = "msc33_46_legendre_projection_family"
    seed_scope = "msc33_46_legendre_projection_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        target_degree = 3 + (difficulty - 1) // 2
        projection_degree = target_degree - 1 - int(difficulty >= 8)
        bound = 2 + difficulty // 2
        a = rng.choice([value for value in range(-bound, bound + 1) if value])
        b = rng.randint(-bound, bound)
        x = sp.Symbol("x")
        target = sp.expand((a * x + b) ** target_degree)
        basis = _legendre_polynomials(projection_degree)
        projection = sp.Integer(0)
        legendre_coefficients: list[Fraction] = []
        for order, polynomial in enumerate(basis):
            coefficient = sp.Rational(2 * order + 1, 2) * _polynomial_moment(target * polynomial)
            legendre_coefficients.append(Fraction(int(coefficient.p), int(coefficient.q)))
            projection += coefficient * polynomial
        projection = sp.expand(projection)
        coefficients = _monomial_coefficients(projection, projection_degree)
        error = _polynomial_moment((target - projection) ** 2)
        target_coefficients = _monomial_coefficients(target, target_degree)
        spec = {
            "spec_version": 1,
            "task_type": "legendre_projection",
            "inputs": {
                "a": a,
                "b": b,
                "target_degree": target_degree,
                "projection_degree": projection_degree,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["projection", "squared_error"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {
                "projection": [fraction_text(value) for value in coefficients],
                "squared_error": fraction_text(error),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"legendre_projection:target=({a},{b},{target_degree}):degree={projection_degree}"
        )
        steps = (
            step_text(
                "legendre_projection_coefficients",
                target_coefficients=[fraction_text(value) for value in target_coefficients],
                legendre_coefficients=[fraction_text(value) for value in legendre_coefficients],
                monomial_coefficients=[fraction_text(value) for value in coefficients],
            ),
            step_text(
                "squared_residual",
                squared_error=fraction_text(error),
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"In L^2([-1, 1]) with <f,g> = integral_(-1)^1 f*g dx, find the "
            f"best polynomial approximation of degree at most "
            f"{values['projection_degree']} to f(x) = "
            f"({values['a']}*x + ({values['b']}))**{values['target_degree']}. "
            "Use the Legendre basis. Return a JSON object with keys projection "
            "(a list of exact rational coefficients of x**0, x**1, ... in "
            "ascending monomial order) and squared_error (the exact rational "
            "value of integral_(-1)^1 (f - projection)**2 dx)."
        )


@register_generator
class LegendreProjectionWordProblemGenerator(LegendreProjectionGenerator):
    generator_id = "msc33_46_legendre_projection_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A signal f(x) = "
            f"({values['a']}*x + ({values['b']}))**{values['target_degree']} "
            "on [-1, 1] is approximated in mean-square by a polynomial of "
            f"degree at most {values['projection_degree']}. Using the standard "
            "Legendre orthogonal basis, find that best approximation and its "
            "squared L^2 error. Return JSON with keys projection (exact "
            "rational monomial coefficients in ascending order) and "
            "squared_error (exact rational)."
        )


@register_generator
class ForcedOscillatorActionGenerator(L2SpecGenerator):
    generator_id = "msc26_49_70_forced_oscillator_action_v1"
    verifier_id = "msc26_49_70_forced_oscillator_action_verifier_v1"
    msc_codes = ("26A06", "49K15", "70J10")
    msc_primary = "70"
    branch_name = "calculus_variations_mechanics_bridge"
    framing_type = "symbolic"
    structure_family = "msc26_49_70_forced_oscillator_action_family"
    seed_scope = "msc26_49_70_forced_oscillator_action_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        frequency = 1 + difficulty // 2
        mass = rng.randint(1, 3)
        spring = mass * frequency**2
        bound = 2 + difficulty
        force = rng.randint(-bound, bound)
        left = rng.randint(-bound, bound)
        right = rng.randint(-bound, bound)
        t = sp.Symbol("t")
        equilibrium = sp.Rational(force, spring)
        cosine_coefficient = left - equilibrium
        sine_coefficient = (right - equilibrium - cosine_coefficient * sp.cos(frequency)) / sp.sin(
            frequency
        )
        trajectory = (
            equilibrium
            + cosine_coefficient * sp.cos(frequency * t)
            + sine_coefficient * sp.sin(frequency * t)
        )
        velocity_at_zero = sp.diff(trajectory, t).subs(t, 0)
        energy = (
            sp.Rational(mass, 2) * velocity_at_zero**2
            + sp.Rational(spring, 2) * left**2
            - force * left
        )
        spec = {
            "spec_version": 1,
            "task_type": "forced_oscillator_action",
            "inputs": {
                "mass": mass,
                "spring": spring,
                "force": force,
                "frequency": frequency,
                "boundaries": [left, right],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["trajectory", "energy"],
            },
        }
        answer = json.dumps(
            {"trajectory": sp.sstr(trajectory), "energy": sp.sstr(energy)},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"forced_oscillator:m={mass}:k={spring}:F={force}"
            f":q={frequency}:boundaries={(left, right)}"
        )
        steps = (
            step_text(
                "euler_lagrange_solution",
                equilibrium=sp.sstr(equilibrium),
                cosine_coefficient=sp.sstr(cosine_coefficient),
                sine_coefficient=sp.sstr(sine_coefficient),
            ),
            step_text(
                "stationary_trajectory",
                trajectory=sp.sstr(trajectory),
                left=left,
                right=right,
            ),
            step_text(
                "conserved_energy",
                velocity_at_zero=sp.sstr(velocity_at_zero),
                energy=sp.sstr(energy),
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        left, right = values["boundaries"]
        return (
            "A forced oscillator has action "
            f"S[x] = integral_0^1 [({values['mass']})/2*x'(t)**2 - "
            f"({values['spring']})/2*x(t)**2 + ({values['force']})*x(t)] dt, "
            f"with x(0) = {left} and x(1) = {right}. Find the stationary "
            "trajectory and its conserved energy "
            f"E = ({values['mass']})/2*x'(t)**2 + "
            f"({values['spring']})/2*x(t)**2 - ({values['force']})*x(t). "
            "Return a JSON object "
            "with keys trajectory (an exact expression in t) and energy (an "
            "exact constant)."
        )


@register_generator
class ForcedOscillatorActionWordProblemGenerator(ForcedOscillatorActionGenerator):
    generator_id = "msc26_49_70_forced_oscillator_action_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        left, right = values["boundaries"]
        return (
            "A unit-time mechanical action for a forced oscillator is "
            f"S[x] = integral_0^1 [({values['mass']})/2*x'(t)**2 - "
            f"({values['spring']})/2*x(t)**2 + ({values['force']})*x(t)] dt, "
            f"with endpoints x(0) = {left} and x(1) = {right}. Determine the "
            "path that makes the action stationary and the conserved energy "
            f"E = ({values['mass']})/2*x'(t)**2 + "
            f"({values['spring']})/2*x(t)**2 - ({values['force']})*x(t). "
            "Return JSON with keys "
            "trajectory (exact expression in t) and energy (exact constant)."
        )
