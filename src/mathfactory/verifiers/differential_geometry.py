from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_rational, parse_sympy_expression
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _fraction_text(value: sp.Expr) -> str:
    rational = sp.Rational(value)
    return str(Fraction(int(rational.p), int(rational.q)))


def _curvature_steps(
    expression: sp.Expr,
    point: tuple[int, int],
) -> tuple[str, ...]:
    x, y = sp.symbols("x y")
    fx = sp.diff(expression, x)
    fy = sp.diff(expression, y)
    fxx = sp.diff(fx, x)
    fxy = sp.diff(fx, y)
    fyy = sp.diff(fy, y)
    substitutions = {x: point[0], y: point[1]}
    fx_value = sp.simplify(fx.subs(substitutions))
    fy_value = sp.simplify(fy.subs(substitutions))
    fxx_value = sp.simplify(fxx.subs(substitutions))
    fxy_value = sp.simplify(fxy.subs(substitutions))
    fyy_value = sp.simplify(fyy.subs(substitutions))
    numerator = sp.simplify(fxx_value * fyy_value - fxy_value**2)
    denominator = sp.simplify(1 + fx_value**2 + fy_value**2)
    value = sp.simplify(numerator / denominator**2)
    return (
        step_text(
            "local_derivatives",
            fx=sp.sstr(fx_value),
            fy=sp.sstr(fy_value),
            fxx=sp.sstr(fxx_value),
            fxy=sp.sstr(fxy_value),
            fyy=sp.sstr(fyy_value),
        ),
        step_text(
            "curvature_formula",
            numerator=sp.sstr(numerator),
            denominator=sp.sstr(denominator),
            value=_fraction_text(value),
        ),
    )


@register_verifier
class GraphGaussianCurvatureVerifier(SpecVerifierBase):
    verifier_id = "msc53_graph_gaussian_curvature_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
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
        level, step_checks = verify_optional_steps(steps, _curvature_steps(expression, point))
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("first_second_derivatives", "gaussian_curvature_verified", *step_checks),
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
