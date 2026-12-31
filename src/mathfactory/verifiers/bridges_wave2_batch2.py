from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expression_is_zero,
    expressions_equivalent,
    parse_json_answer,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value, trig_expression_zero


def _matrix_value(value: object) -> Fraction:
    return fraction_value(value, label="matrix entry")


def _expected_forcing_transform(coefficients: Sequence[int], b: int) -> sp.Expr:
    s = sp.Symbol("s")
    return sum(
        coefficient * sp.factorial(power) / (s - b) ** (power + 1)
        for power, coefficient in enumerate(coefficients)
    )


def _expected_ode_solution(
    a: int,
    b: int,
    coefficients: Sequence[int],
    y0: int,
) -> sp.Expr:
    t = sp.Symbol("t")
    if a + b != 0:
        q_coefficients = [sp.Rational(0) for _ in coefficients]
        for power in range(len(coefficients) - 1, -1, -1):
            higher = (power + 1) * q_coefficients[power + 1] if power + 1 < len(coefficients) else 0
            q_coefficients[power] = sp.Rational(
                coefficients[power] - higher,
                a + b,
            )
        particular = sum(
            coefficient * t**power for power, coefficient in enumerate(q_coefficients)
        ) * sp.exp(b * t)
    else:
        particular = sum(
            sp.Rational(coefficient, power + 1) * t ** (power + 1)
            for power, coefficient in enumerate(coefficients)
        ) * sp.exp(-a * t)
    constant = y0 - particular.subs(t, 0)
    return sp.expand(particular + constant * sp.exp(-a * t))


@register_verifier
class QuantumMeasurementVerifier(SpecVerifierBase):
    verifier_id = "msc15_81_quantum_measurement_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        hamiltonian, basis, state = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "eigenvalues",
            "probabilities",
            "expectation",
        }:
            raise CandidateParseError(
                "candidate must contain eigenvalues, probabilities, expectation"
            )
        raw_eigenvalues = candidate["eigenvalues"]
        raw_probabilities = candidate["probabilities"]
        if (
            not isinstance(raw_eigenvalues, list)
            or not isinstance(raw_probabilities, list)
            or len(raw_eigenvalues) != len(basis)
            or len(raw_probabilities) != len(basis)
        ):
            raise CandidateParseError("eigenvalues and probabilities must match basis")
        eigenvalues = [fraction_value(value, label="eigenvalue") for value in raw_eigenvalues]
        probabilities = [fraction_value(value, label="probability") for value in raw_probabilities]
        expectation = fraction_value(candidate["expectation"], label="expectation")
        size = len(state)
        norm_squared = sum(value * value for value in state)
        expected_probabilities = []
        for index in range(size):
            vector = [basis[row][index] for row in range(size)]
            norm = sum(value * value for value in vector)
            if norm != 1:
                raise CandidateParseError("basis vectors must be normalized")
            for other_index in range(index + 1, size):
                other = [basis[row][other_index] for row in range(size)]
                if sum(a * b for a, b in zip(vector, other, strict=True)) != 0:
                    raise CandidateParseError("basis vectors must be orthogonal")
            hv = [
                sum(hamiltonian[row][column] * vector[column] for column in range(size))
                for row in range(size)
            ]
            rayleigh = sum(vector[row] * hv[row] for row in range(size))
            if any(hv[row] != rayleigh * vector[row] for row in range(size)):
                raise CandidateParseError("basis vector is not an eigenvector")
            if eigenvalues[index] != rayleigh:
                raise CandidateParseError("incorrect eigenvalue")
            projection = sum(vector[row] * state[row] for row in range(size))
            expected_probabilities.append(projection * projection / norm_squared)
        expected_expectation = sum(
            eigenvalue * probability
            for eigenvalue, probability in zip(eigenvalues, expected_probabilities, strict=True)
        )
        if probabilities != expected_probabilities:
            raise CandidateParseError("incorrect measurement probabilities")
        if expectation != expected_expectation:
            raise CandidateParseError("incorrect expectation")
        expected_steps = (
            step_text(
                "spectral_data",
                eigenvalues=[fraction_text(value) for value in eigenvalues],
                state=state,
            ),
            step_text(
                "measurement_probabilities",
                probabilities=[fraction_text(value) for value in expected_probabilities],
            ),
            step_text(
                "expectation",
                expectation=fraction_text(expected_expectation),
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "eigenbasis_verified",
                "measurement_probabilities_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[list[list[Fraction]], list[list[Fraction]], list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "quantum_measurement":
            raise CandidateParseError("unexpected task_type for measurement verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_hamiltonian = inputs.get("hamiltonian")
        raw_basis = inputs.get("basis")
        state = inputs.get("state")
        if not isinstance(raw_hamiltonian, list) or not 2 <= len(raw_hamiltonian) <= 5:
            raise CandidateParseError("hamiltonian must be a square matrix")
        size = len(raw_hamiltonian)
        hamiltonian = []
        for row in raw_hamiltonian:
            if not isinstance(row, list) or len(row) != size:
                raise CandidateParseError("hamiltonian must be square")
            hamiltonian.append([_matrix_value(value) for value in row])
        if any(
            hamiltonian[row][column] != hamiltonian[column][row]
            for row in range(size)
            for column in range(size)
        ):
            raise CandidateParseError("hamiltonian must be Hermitian")
        if not isinstance(raw_basis, list) or len(raw_basis) != size:
            raise CandidateParseError("basis must have one vector per dimension")
        basis = []
        for row in raw_basis:
            if not isinstance(row, list) or len(row) != size:
                raise CandidateParseError("basis must be a square matrix")
            basis.append([_matrix_value(value) for value in row])
        if (
            not isinstance(state, list)
            or len(state) != size
            or any(isinstance(value, bool) or not isinstance(value, int) for value in state)
            or not any(state)
        ):
            raise CandidateParseError("state must be a nonzero integer vector")
        return hamiltonian, basis, state


@register_verifier
class LaplaceODEBridgeVerifier(SpecVerifierBase):
    verifier_id = "msc34_44_laplace_ode_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        a, b, coefficients, y0 = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "laplace",
            "solution",
        }:
            raise CandidateParseError("candidate must contain laplace and solution")
        s = sp.Symbol("s")
        t = sp.Symbol("t")
        laplace = parse_sympy_expression(candidate["laplace"])
        solution = parse_sympy_expression(candidate["solution"])
        if not laplace.free_symbols.issubset({s}):
            raise CandidateParseError("Laplace transform must be in s")
        if not solution.free_symbols.issubset({t}):
            raise CandidateParseError("solution must be in t")
        forcing = sum(
            coefficient * t**power for power, coefficient in enumerate(coefficients)
        ) * sp.exp(b * t)
        if not trig_expression_zero(sp.diff(solution, t) + a * solution - forcing):
            raise CandidateParseError("solution does not satisfy the ODE")
        if not expressions_equivalent(solution.subs(t, 0), sp.Integer(y0)):
            raise CandidateParseError("initial condition is not satisfied")
        laplace_forcing = _expected_forcing_transform(coefficients, b)
        if not expressions_equivalent(
            (s + a) * laplace - y0 - laplace_forcing,
            sp.Integer(0),
        ):
            raise CandidateParseError("Laplace transform does not match the ODE")
        expected_laplace = sp.cancel((laplace_forcing + y0) / (s + a))
        expected_solution = _expected_ode_solution(a, b, coefficients, y0)
        expected_steps = (
            step_text(
                "transfer_function",
                forcing_transform=sp.sstr(laplace_forcing),
                numerator=sp.sstr(laplace_forcing + y0),
                denominator=sp.sstr(s + a),
                laplace=sp.sstr(expected_laplace),
            ),
            step_text(
                "initial_conditions",
                y0=y0,
                solution=sp.sstr(expected_solution),
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "time_domain_ode_verified",
                "laplace_domain_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, list[int], int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "laplace_ode":
            raise CandidateParseError("unexpected task_type for Laplace ODE verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        a = inputs.get("a")
        b = inputs.get("b")
        coefficients = inputs.get("forcing")
        y0 = inputs.get("y0")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value == 0 for value in (a, b)
        ):
            raise CandidateParseError("a and b must be nonzero integers")
        if (
            not isinstance(coefficients, list)
            or not 1 <= len(coefficients) <= 6
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in coefficients
            )
            or coefficients[-1] == 0
        ):
            raise CandidateParseError("forcing must be a bounded polynomial")
        if isinstance(y0, bool) or not isinstance(y0, int):
            raise CandidateParseError("y0 must be an integer")
        return a, b, list(coefficients), y0


@register_verifier
class ChannelHeatCoefficientsVerifier(SpecVerifierBase):
    verifier_id = "msc15_76_80_channel_heat_coefficients_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        height, viscosity, conductivity, gradient, gradient_slope, top_velocity, cold, hot = (
            self._parse_spec(spec)
        )
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "velocity_coefficients",
            "temperature_coefficients",
        }:
            raise CandidateParseError(
                "candidate must contain velocity_coefficients and temperature_coefficients"
            )
        raw_velocity = candidate["velocity_coefficients"]
        raw_temperature = candidate["temperature_coefficients"]
        velocity_degree = 3 if gradient_slope else 2
        temperature_degree = 2 * velocity_degree
        if (
            not isinstance(raw_velocity, list)
            or len(raw_velocity) != velocity_degree + 1
            or not isinstance(raw_temperature, list)
            or len(raw_temperature) != temperature_degree + 1
        ):
            raise CandidateParseError("coefficient list lengths do not match the specified degrees")
        velocity = [fraction_value(value, label="velocity coefficient") for value in raw_velocity]
        temperature = [
            fraction_value(value, label="temperature coefficient") for value in raw_temperature
        ]
        y = sp.Symbol("y")
        u = sum(value * y**power for power, value in enumerate(velocity))
        profile = sum(value * y**power for power, value in enumerate(temperature))
        if not expression_is_zero(viscosity * sp.diff(u, y, 2) - gradient - gradient_slope * y):
            raise CandidateParseError("velocity does not satisfy Poiseuille equation")
        if not expression_is_zero(
            conductivity * sp.diff(profile, y, 2) + viscosity * sp.diff(u, y) ** 2
        ):
            raise CandidateParseError("temperature does not satisfy dissipation equation")
        if not expressions_equivalent(u.subs(y, 0), sp.Integer(0)):
            raise CandidateParseError("lower velocity boundary is not satisfied")
        if not expressions_equivalent(u.subs(y, height), sp.Integer(top_velocity)):
            raise CandidateParseError("upper velocity boundary is not satisfied")
        if not expressions_equivalent(profile.subs(y, 0), sp.Integer(cold)):
            raise CandidateParseError("cold boundary is not satisfied")
        if not expressions_equivalent(profile.subs(y, height), sp.Integer(hot)):
            raise CandidateParseError("hot boundary is not satisfied")
        expected_steps = (
            step_text(
                "velocity_coefficients",
                coefficients=[fraction_text(value) for value in velocity],
            ),
            step_text(
                "temperature_coefficients",
                coefficients=[fraction_text(value) for value in temperature],
            ),
            step_text(
                "boundary_conditions",
                velocity_at_0="0",
                velocity_at_height=fraction_text(top_velocity),
                cold=fraction_text(cold),
                hot=fraction_text(hot),
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "poiseuille_profile_verified",
                "viscous_dissipation_profile_verified",
                "boundary_conditions_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[int, int, int, int, int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "channel_heat_coefficients":
            raise CandidateParseError("unexpected task_type for channel verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        values = []
        for key in (
            "height",
            "viscosity",
            "conductivity",
            "gradient",
            "gradient_slope",
            "top_velocity",
            "cold",
            "hot",
        ):
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise CandidateParseError(f"{key} must be an integer")
            values.append(value)
        if any(value <= 0 for value in values[:3]) or values[3] == 0:
            raise CandidateParseError("invalid channel parameters")
        return (
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            values[7],
        )
