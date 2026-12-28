from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_sympy_expression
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
        self.require_no_steps(steps)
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

        orthogonal: list[sp.Expr] = []
        for order in range(degree + 1):
            value = x**order
            for previous in orthogonal:
                coefficient = sp.cancel(inner(x**order, previous) / inner(previous, previous))
                value = sp.expand(value - coefficient * previous)
            orthogonal.append(sp.expand(value))
        if sp.expand(candidate - orthogonal[degree]) != 0:
            raise CandidateParseError("candidate is not the monic orthogonal polynomial")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("gram_schmidt_reconstructed", "monic_polynomial_verified"),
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
