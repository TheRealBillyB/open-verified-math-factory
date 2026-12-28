from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_rational, parse_sympy_expression
from .spec_base import SpecVerifierBase


@register_verifier
class GraphGaussianCurvatureVerifier(SpecVerifierBase):
    verifier_id = "msc53_graph_gaussian_curvature_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        expression, point = self._parse_spec(spec)
        candidate = parse_exact_rational(candidate_answer)
        x, y = sp.symbols("x y")
        try:
            polynomial = sp.Poly(sp.expand(expression), x, y)
        except sp.PolynomialError as exc:
            raise CandidateParseError("surface must be a polynomial graph") from exc
        if polynomial.total_degree() > 6:
            raise CandidateParseError("surface polynomial degree is too high")
        fx = sp.diff(expression, x)
        fy = sp.diff(expression, y)
        fxx = sp.diff(fx, x)
        fxy = sp.diff(fx, y)
        fyy = sp.diff(fy, y)
        curvature = (fxx * fyy - fxy**2) / (1 + fx**2 + fy**2) ** 2
        value = sp.simplify(curvature.subs({x: point[0], y: point[1]}))
        if not value.is_Rational:
            raise CandidateParseError("curvature value must be rational")
        expected = Fraction(int(value.p), int(value.q))
        if candidate != expected:
            raise CandidateParseError("candidate does not match the Gaussian curvature")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("first_second_derivatives", "gaussian_curvature_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[sp.Expr, tuple[int, int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "graph_gaussian_curvature":
            raise CandidateParseError("unexpected task_type for curvature verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        expression_text = inputs.get("expression")
        point = inputs.get("point")
        if not isinstance(expression_text, str):
            raise CandidateParseError("expression must be a string")
        expression = parse_sympy_expression(expression_text)
        if not expression.free_symbols.issubset({sp.Symbol("x"), sp.Symbol("y")}):
            raise CandidateParseError("surface may only use x and y")
        # The safe parser may preserve unevaluated nested Add nodes. Simplify and
        # expand through SymPy only; no string evaluation is involved.
        expression = sp.expand(sp.simplify(expression))
        if not isinstance(point, list) or len(point) != 2:
            raise CandidateParseError("point must be [x, y]")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not -20 <= value <= 20
            for value in point
        ):
            raise CandidateParseError("point must contain bounded integers")
        return expression, (point[0], point[1])
