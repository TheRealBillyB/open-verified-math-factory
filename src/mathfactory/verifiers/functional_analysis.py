from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_sympy_expression
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


@register_verifier
class GramSchmidtPolynomialVerifier(SpecVerifierBase):
    verifier_id = "msc46_gram_schmidt_polynomial_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        a, b, degree = self._parse_spec(spec)
        x = sp.Symbol("x")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({x}):
            raise CandidateParseError("answer must be an expression in x")
        candidate = sp.expand(sp.simplify(candidate))

        def moment(power: int) -> sp.Rational:
            return sp.Rational(
                b ** (power + 1) - a ** (power + 1),
                power + 1,
            )

        def inner(left: sp.Expr, right: sp.Expr) -> sp.Expr:
            polynomial = sp.Poly(sp.expand(left * right), x)
            total = sp.Rational(0)
            for powers, coefficient in polynomial.terms():
                total += coefficient * moment(powers[0])
            return total

        projections: list[dict[str, object]] = []
        norms_squared: list[str] = []
        orthogonal: list[sp.Expr] = []
        for order in range(degree + 1):
            value = x**order
            coefficients: list[str] = []
            for previous in orthogonal:
                coefficient = sp.cancel(inner(x**order, previous) / inner(previous, previous))
                coefficients.append(sp.sstr(coefficient))
                value = sp.expand(value - coefficient * previous)
            value = sp.expand(value)
            orthogonal.append(value)
            norms_squared.append(sp.sstr(sp.cancel(inner(value, value))))
            if order:
                projections.append(
                    {
                        "order": order,
                        "coefficients": coefficients,
                        "residual": sp.sstr(value),
                    }
                )
        if sp.expand(candidate - orthogonal[degree]) != 0:
            raise CandidateParseError("candidate is not the monic orthogonal polynomial")
        expected_steps = (
            step_text("gram_schmidt_projections", projections=projections),
            step_text("gram_schmidt_norms", norms_squared=norms_squared),
            step_text(
                "monic_orthogonal_polynomial",
                degree=degree,
                polynomial=sp.sstr(orthogonal[degree]),
                monic=True,
            ),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=(
                "gram_schmidt_reconstructed",
                "monic_polynomial_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "gram_schmidt_polynomial":
            raise CandidateParseError("unexpected task_type for Gram-Schmidt verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        a = inputs.get("a")
        b = inputs.get("b")
        degree = inputs.get("degree")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not -1000 <= value <= 1000
            for value in (a, b)
        ):
            raise CandidateParseError("interval endpoints must be bounded integers")
        if a >= b:
            raise CandidateParseError("interval must satisfy a < b")
        if isinstance(degree, bool) or not isinstance(degree, int) or not 1 <= degree <= 8:
            raise CandidateParseError("degree must be from 1 to 8")
        return a, b, degree
