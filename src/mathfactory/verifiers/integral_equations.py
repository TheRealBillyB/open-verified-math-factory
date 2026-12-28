from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expression_is_zero,
    parse_sympy_expression,
)
from .spec_base import SpecVerifierBase


def _monomial_moment(expression: sp.Expr, variable: sp.Symbol, shift: int) -> sp.Expr:
    """Integrate a polynomial against x**shift on [0, 1], with exact fallback."""

    try:
        polynomial = sp.Poly(sp.expand(expression), variable)
    except sp.PolynomialError:
        return sp.integrate(variable**shift * expression, (variable, 0, 1))
    total = sp.Rational(0)
    for powers, coefficient in polynomial.terms():
        total += coefficient / (powers[0] + shift + 1)
    return total


@register_verifier
class FredholmSeparableVerifier(SpecVerifierBase):
    verifier_id = "msc45_fredholm_separable_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        kernel, forcing, scale = self._parse_spec(spec)
        x = sp.Symbol("x")
        t = sp.Symbol("t")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({x}):
            raise CandidateParseError("solution must be an expression in x")
        forcing_expr = sum(coefficient * x**power for power, coefficient in enumerate(forcing))
        integral_terms = []
        for power, coefficient in enumerate(kernel):
            moment = _monomial_moment(candidate.subs(x, t), t, power)
            integral_terms.append(coefficient * x**power * moment)
        residual = candidate - forcing_expr - scale * sum(integral_terms)
        if not expression_is_zero(residual):
            raise CandidateParseError("candidate does not satisfy the integral equation")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("kernel_moments_integrated", "integral_residual_zero"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[int], list[int], int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "fredholm_separable":
            raise CandidateParseError("unexpected task_type for Fredholm verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        kernel = inputs.get("kernel")
        forcing = inputs.get("forcing")
        scale = inputs.get("scale")
        if (
            not isinstance(kernel, list)
            or not 1 <= len(kernel) <= 8
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in kernel
            )
            or not any(kernel)
        ):
            raise CandidateParseError("kernel must contain bounded nonzero integers")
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
        if isinstance(scale, bool) or not isinstance(scale, int) or scale == 0:
            raise CandidateParseError("scale must be a nonzero integer")
        return list(kernel), list(forcing), scale
