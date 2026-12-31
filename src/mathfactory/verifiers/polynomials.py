from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    parse_json_answer,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


@register_verifier
class PolynomialRootsVerifier(SpecVerifierBase):
    verifier_id = "msc13_polynomial_roots_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        expression, degree = self._parse_spec(spec)
        roots = parse_json_answer(candidate_answer)
        if not isinstance(roots, list) or len(roots) != degree:
            raise CandidateParseError("candidate must be a JSON list of the stated length")
        if any(isinstance(root, bool) or not isinstance(root, int) for root in roots):
            raise CandidateParseError("roots must be integers")

        x = sp.Symbol("x")
        polynomial = sp.Poly(expression, x)
        if polynomial.degree() != degree:
            raise CandidateParseError("problem_spec degree does not match the polynomial")
        leading_coefficient = polynomial.LC()
        product = leading_coefficient * sp.prod(x - root for root in roots)
        if sp.expand(product - expression) != 0:
            raise CandidateParseError("candidate roots do not reconstruct the polynomial")

        expected_steps = self._derive_steps(expression, degree)
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("polynomial_valid", "roots_reconstruct_polynomial", *step_checks),
        )

    @staticmethod
    def _derive_steps(expression: sp.Expr, degree: int) -> tuple[str, ...]:
        x = sp.Symbol("x")
        leading_coefficient = int(sp.Poly(expression, x).LC())
        roots: list[int] = []
        for factor, multiplicity in sp.factor_list(expression, x)[1]:
            factor_roots = sp.Poly(factor, x).all_roots()
            if len(factor_roots) != 1:
                raise CandidateParseError("polynomial roots must be integers")
            root = sp.simplify(factor_roots[0])
            if not root.is_Integer:
                raise CandidateParseError("polynomial roots must be integers")
            roots.extend([int(root)] * multiplicity)
        if len(roots) != degree:
            raise CandidateParseError("polynomial factorization does not match the degree")
        roots.sort()
        counts = Counter(roots)
        factor_data = [
            {
                "factor": sp.sstr(x - root),
                "root": root,
                "multiplicity": multiplicity,
            }
            for root, multiplicity in sorted(counts.items())
        ]
        return (
            step_text(
                "polynomial_factorization",
                leading_coefficient=leading_coefficient,
                factors=factor_data,
            ),
            step_text(
                "root_substitution",
                substitutions=[
                    {
                        "root": root,
                        "value": sp.sstr(sp.expand(expression.subs(x, root))),
                    }
                    for root in sorted(counts)
                ],
                roots=roots,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[sp.Expr, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "polynomial_roots":
            raise CandidateParseError("unexpected task_type for polynomial roots verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        expression_text = inputs.get("expression")
        degree = inputs.get("degree")
        if not isinstance(expression_text, str):
            raise CandidateParseError("polynomial expression must be a string")
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
            raise CandidateParseError("degree must be a positive integer")
        expression = sp.expand(sp.simplify(parse_sympy_expression(expression_text)))
        x = sp.Symbol("x")
        try:
            polynomial = sp.Poly(expression, x)
        except Exception as exc:
            raise CandidateParseError("expression is not a polynomial in x") from exc
        if polynomial.degree() != degree:
            raise CandidateParseError("polynomial degree does not match the spec")
        return expression, degree
