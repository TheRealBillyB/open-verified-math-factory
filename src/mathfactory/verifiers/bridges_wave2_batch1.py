from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expressions_equivalent,
    parse_json_answer,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import exact_constant, fraction_text, fraction_value, trig_expression_zero


@register_verifier
class MatrixSchurStabilityVerifier(SpecVerifierBase):
    verifier_id = "msc15_37_matrix_schur_stability_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        numerator, scale = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "trace",
            "determinant",
            "schur_stable",
        }:
            raise CandidateParseError("candidate must contain trace, determinant, schur_stable")
        trace = fraction_value(candidate["trace"], label="trace")
        determinant = fraction_value(candidate["determinant"], label="determinant")
        if not isinstance(candidate["schur_stable"], bool):
            raise CandidateParseError("schur_stable must be boolean")
        expected_trace = Fraction(numerator[0][0] + numerator[1][1], scale)
        expected_determinant = Fraction(
            numerator[0][0] * numerator[1][1] - numerator[0][1] * numerator[1][0],
            scale * scale,
        )
        if trace != expected_trace or determinant != expected_determinant:
            raise CandidateParseError("trace or determinant is incorrect")
        discriminant = trace * trace - 4 * determinant
        if discriminant < 0:
            stable = determinant < 1
        else:
            root_discriminant = sp.sqrt(
                sp.Rational(discriminant.numerator, discriminant.denominator)
            )
            trace_expr = sp.Rational(trace.numerator, trace.denominator)
            roots = [
                (trace_expr + root_discriminant) / 2,
                (trace_expr - root_discriminant) / 2,
            ]
            stable = True
            for root in roots:
                difference = sp.simplify(root * root - 1)
                if difference.is_negative:
                    continue
                stable = False
                break
        if candidate["schur_stable"] != stable:
            raise CandidateParseError("incorrect Schur stability classification")
        expected_steps = (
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
                trace=fraction_text(expected_trace),
                determinant=fraction_text(expected_determinant),
            ),
            step_text(
                "schur_classification",
                discriminant=fraction_text(
                    expected_trace * expected_trace - 4 * expected_determinant
                ),
                schur_stable=stable,
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "trace_determinant_verified",
                "eigenvalue_stability_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[list[int]], int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "matrix_schur_stability":
            raise CandidateParseError("unexpected task_type for Schur verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        numerator = inputs.get("numerator_matrix")
        scale = inputs.get("scale")
        if (
            not isinstance(numerator, list)
            or len(numerator) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in numerator)
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for row in numerator
                for value in row
            )
        ):
            raise CandidateParseError("numerator_matrix must be a 2x2 integer matrix")
        if isinstance(scale, bool) or not isinstance(scale, int) or not 1 <= scale <= 100:
            raise CandidateParseError("scale must be from 1 to 100")
        return numerator, scale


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


def _moment(expression: sp.Expr) -> Fraction:
    x = sp.Symbol("x")
    polynomial = sp.Poly(sp.expand(expression), x)
    total = Fraction(0)
    for power in range(polynomial.degree() + 1):
        coefficient = sp.Rational(polynomial.coeff_monomial(x**power))
        total += Fraction(int(coefficient.p), int(coefficient.q)) * _legendre_moment(power)
    return total


def _monomial_coefficients(expression: sp.Expr, degree: int) -> list[Fraction]:
    x = sp.Symbol("x")
    polynomial = sp.Poly(sp.expand(expression), x)
    coefficients = []
    for power in range(degree + 1):
        coefficient = sp.Rational(polynomial.coeff_monomial(x**power))
        coefficients.append(Fraction(int(coefficient.p), int(coefficient.q)))
    return coefficients


@register_verifier
class LegendreProjectionVerifier(SpecVerifierBase):
    verifier_id = "msc33_46_legendre_projection_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        a, b, target_degree, projection_degree = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "projection",
            "squared_error",
        }:
            raise CandidateParseError("candidate must contain projection and squared_error")
        raw_projection = candidate["projection"]
        if not isinstance(raw_projection, list) or len(raw_projection) != projection_degree + 1:
            raise CandidateParseError("projection must have degree + 1 coefficients")
        projection_coefficients = [
            fraction_value(value, label="projection coefficient") for value in raw_projection
        ]
        error = fraction_value(candidate["squared_error"], label="squared_error")
        if error < 0:
            raise CandidateParseError("squared error must be nonnegative")

        x = sp.Symbol("x")
        target = sp.expand((a * x + b) ** target_degree)
        projection_expr = sp.Integer(0)
        legendre_coefficients: list[Fraction] = []
        for order, polynomial in enumerate(_legendre_polynomials(projection_degree)):
            coefficient = sp.Rational(2 * order + 1, 2) * _moment(target * polynomial)
            legendre_coefficients.append(Fraction(int(coefficient.p), int(coefficient.q)))
            projection_expr += coefficient * polynomial
        projection_expr = sp.expand(projection_expr)
        expected_coefficients = _monomial_coefficients(projection_expr, projection_degree)
        if projection_coefficients != expected_coefficients:
            raise CandidateParseError("candidate is not the L2 projection")
        expected_error = _moment((target - projection_expr) ** 2)
        if error != expected_error:
            raise CandidateParseError("incorrect squared projection error")
        expected_steps = (
            step_text(
                "legendre_projection_coefficients",
                target_coefficients=[
                    fraction_text(value) for value in _monomial_coefficients(target, target_degree)
                ],
                legendre_coefficients=[fraction_text(value) for value in legendre_coefficients],
                monomial_coefficients=[fraction_text(value) for value in expected_coefficients],
            ),
            step_text(
                "squared_residual",
                squared_error=fraction_text(expected_error),
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "legendre_projection_verified",
                "squared_error_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "legendre_projection":
            raise CandidateParseError("unexpected task_type for projection verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        a = inputs.get("a")
        b = inputs.get("b")
        target_degree = inputs.get("target_degree")
        projection_degree = inputs.get("projection_degree")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
            raise CandidateParseError("a and b must be integers")
        if a == 0:
            raise CandidateParseError("a must be nonzero")
        if (
            isinstance(target_degree, bool)
            or not isinstance(target_degree, int)
            or not 1 <= target_degree <= 12
        ):
            raise CandidateParseError("target_degree must be from 1 to 12")
        if (
            isinstance(projection_degree, bool)
            or not isinstance(projection_degree, int)
            or not 0 <= projection_degree < target_degree
        ):
            raise CandidateParseError("projection_degree must be less than target degree")
        return a, b, target_degree, projection_degree


@register_verifier
class ForcedOscillatorActionVerifier(SpecVerifierBase):
    verifier_id = "msc26_49_70_forced_oscillator_action_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        mass, spring, force, frequency, left, right = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "trajectory",
            "energy",
        }:
            raise CandidateParseError("candidate must contain trajectory and energy")
        t = sp.Symbol("t")
        trajectory = parse_sympy_expression(candidate["trajectory"])
        if not trajectory.free_symbols.issubset({t}):
            raise CandidateParseError("trajectory must be an expression in t")
        energy = exact_constant(candidate["energy"], label="energy")
        residual = mass * sp.diff(trajectory, t, 2) + spring * trajectory - force
        if not trig_expression_zero(residual):
            raise CandidateParseError("trajectory does not satisfy Euler-Lagrange")
        if not expressions_equivalent(trajectory.subs(t, 0), sp.Integer(left)):
            raise CandidateParseError("left boundary condition is not satisfied")
        if not expressions_equivalent(trajectory.subs(t, 1), sp.Integer(right)):
            raise CandidateParseError("right boundary condition is not satisfied")
        energy_expression = (
            sp.Rational(mass, 2) * sp.diff(trajectory, t) ** 2
            + sp.Rational(spring, 2) * trajectory**2
            - force * trajectory
        )
        # For a time-independent Lagrangian, the Euler-Lagrange equation already
        # implies conservation of this Hamiltonian along the trajectory.
        initial_energy = energy_expression.subs(t, 0)
        if not expressions_equivalent(energy, initial_energy):
            raise CandidateParseError("energy does not match the conserved quantity")
        equilibrium = sp.Rational(force, spring)
        cosine_coefficient = left - equilibrium
        sine_coefficient = (right - equilibrium - cosine_coefficient * sp.cos(frequency)) / sp.sin(
            frequency
        )
        expected_trajectory = (
            equilibrium
            + cosine_coefficient * sp.cos(frequency * t)
            + sine_coefficient * sp.sin(frequency * t)
        )
        expected_velocity_at_zero = sp.diff(expected_trajectory, t).subs(t, 0)
        expected_energy = (
            sp.Rational(mass, 2) * expected_velocity_at_zero**2
            + sp.Rational(spring, 2) * left**2
            - force * left
        )
        expected_steps = (
            step_text(
                "euler_lagrange_solution",
                equilibrium=sp.sstr(equilibrium),
                cosine_coefficient=sp.sstr(cosine_coefficient),
                sine_coefficient=sp.sstr(sine_coefficient),
            ),
            step_text(
                "stationary_trajectory",
                trajectory=sp.sstr(expected_trajectory),
                left=left,
                right=right,
            ),
            step_text(
                "conserved_energy",
                velocity_at_zero=sp.sstr(expected_velocity_at_zero),
                energy=sp.sstr(expected_energy),
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "euler_lagrange_residual_zero",
                "boundary_conditions_verified",
                "conserved_energy_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[int, int, int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "forced_oscillator_action":
            raise CandidateParseError("unexpected task_type for action verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mass = inputs.get("mass")
        spring = inputs.get("spring")
        force = inputs.get("force")
        frequency = inputs.get("frequency")
        boundaries = inputs.get("boundaries")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in (mass, spring, frequency)
        ):
            raise CandidateParseError("mass, spring, and frequency must be positive")
        if spring != mass * frequency**2:
            raise CandidateParseError("frequency must satisfy omega**2 = k/m")
        if isinstance(force, bool) or not isinstance(force, int):
            raise CandidateParseError("force must be an integer")
        if (
            not isinstance(boundaries, list)
            or len(boundaries) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in boundaries)
        ):
            raise CandidateParseError("boundaries must be two integers")
        return mass, spring, force, frequency, boundaries[0], boundaries[1]
