from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expressions_equivalent,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import trig_expression_zero


def _derive_extremal_steps(
    k: int,
    forcing: list[int],
    left: int,
    right: int,
) -> tuple[str, ...]:
    """Independently rebuild the Euler-Lagrange derivation from the spec."""

    x = sp.Symbol("x")
    forcing_expr = sum(coefficient * x**power for power, coefficient in enumerate(forcing))
    y = sp.Function("y")(x)
    y_prime = sp.diff(y, x)
    lagrangian = y_prime**2 - k**2 * y**2 + 2 * forcing_expr * y
    d_l_dy = sp.diff(lagrangian, y)
    d_l_dy_prime = sp.diff(lagrangian, y_prime)
    euler_lagrange = sp.expand(sp.diff(d_l_dy_prime, x) - d_l_dy)

    degree = len(forcing) - 1
    coefficients = [sp.Rational(0) for _ in range(degree + 1)]
    for power in range(degree, -1, -1):
        higher = (power + 2) * (power + 1) * coefficients[power + 2] if power + 2 <= degree else 0
        coefficients[power] = sp.Rational(forcing[power], k**2) - sp.Rational(
            higher,
            k**2,
        )
    particular = sp.expand(
        sum(coefficient * x**power for power, coefficient in enumerate(coefficients))
    )
    c_cos = left - particular.subs(x, 0)
    c_sin = (right - particular.subs(x, 1) - c_cos * sp.cos(k)) / sp.sin(k)
    homogeneous = c_cos * sp.cos(k * x) + c_sin * sp.sin(k * x)
    solution = particular + c_cos * sp.cos(k * x) + c_sin * sp.sin(k * x)
    residual = sp.diff(solution, x, 2) + k**2 * solution - forcing_expr
    return (
        step_text(
            "euler_lagrange_derivative",
            dL_dy=sp.sstr(d_l_dy),
            dL_dy_prime=sp.sstr(d_l_dy_prime),
            equation=sp.sstr(sp.Eq(euler_lagrange, 0)),
        ),
        step_text(
            "extremal_ansatz",
            particular=sp.sstr(particular),
            c_cos=sp.sstr(c_cos),
            c_sin=sp.sstr(c_sin),
            homogeneous=sp.sstr(homogeneous),
        ),
        step_text(
            "extremal_solution",
            solution=sp.sstr(solution),
            residual=sp.sstr(sp.expand(residual)),
            boundaries=[left, right],
        ),
    )


@register_verifier
class EulerLagrangeExtremalVerifier(SpecVerifierBase):
    verifier_id = "msc49_euler_lagrange_extremal_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        k, forcing, left, right = self._parse_spec(spec)
        x = sp.Symbol("x")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({x}):
            raise CandidateParseError("extremal must be an expression in x")
        forcing_expr = sum(coefficient * x**power for power, coefficient in enumerate(forcing))
        residual = sp.diff(candidate, x, 2) + k**2 * candidate - forcing_expr
        if not trig_expression_zero(residual):
            raise CandidateParseError("candidate does not satisfy Euler-Lagrange")
        if not expressions_equivalent(candidate.subs(x, 0), sp.Integer(left)):
            raise CandidateParseError("left boundary condition is not satisfied")
        if not expressions_equivalent(candidate.subs(x, 1), sp.Integer(right)):
            raise CandidateParseError("right boundary condition is not satisfied")
        expected_steps = _derive_extremal_steps(k, forcing, left, right)
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=(
                "euler_lagrange_residual_zero",
                "boundary_conditions_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[int], int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "euler_lagrange_extremal":
            raise CandidateParseError("unexpected task_type for Euler-Lagrange verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        k = inputs.get("k")
        forcing = inputs.get("forcing")
        boundaries = inputs.get("boundaries")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 12:
            raise CandidateParseError("k must be from 1 to 12")
        if (
            not isinstance(forcing, list)
            or not 1 <= len(forcing) <= 8
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in forcing
            )
            or forcing[-1] == 0
        ):
            raise CandidateParseError("forcing must be a bounded nonzero polynomial")
        if (
            not isinstance(boundaries, list)
            or len(boundaries) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in boundaries
            )
        ):
            raise CandidateParseError("boundaries must be two bounded integers")
        return k, list(forcing), boundaries[0], boundaries[1]
