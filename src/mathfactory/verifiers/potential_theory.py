from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text


def _terms(expression: sp.Expr, x: sp.Symbol, y: sp.Symbol) -> list[list[object]]:
    polynomial = sp.Poly(sp.expand(expression), x, y)
    result = []
    for (x_power, y_power), coefficient in sorted(polynomial.terms()):
        if coefficient:
            result.append([int(coefficient), [x_power, y_power]])
    return result


def _expression(terms: object, x: sp.Symbol, y: sp.Symbol) -> sp.Expr:
    if not isinstance(terms, list):
        raise CandidateParseError("polynomial terms must be a list")
    result = 0
    for term in terms:
        if (
            not isinstance(term, list)
            or len(term) != 2
            or not isinstance(term[1], list)
            or len(term[1]) != 2
            or isinstance(term[0], bool)
            or not isinstance(term[0], int)
            or any(
                isinstance(power, bool) or not isinstance(power, int) or power < 0
                for power in term[1]
            )
        ):
            raise CandidateParseError("invalid polynomial term")
        coefficient, powers = term
        result += coefficient * x ** powers[0] * y ** powers[1]
    return sp.expand(result)


@register_verifier
class HarmonicPolynomialVerifier(L3SpecVerifierBase):
    verifier_id = "msc31_harmonic_polynomial_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "harmonic_polynomial":
            raise CandidateParseError("unexpected task_type for potential verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        points = inputs.get("points")
        if (
            not isinstance(points, list)
            or not 1 <= len(points) <= 8
            or any(
                not isinstance(point, list)
                or len(point) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in point)
                for point in points
            )
        ):
            raise CandidateParseError("points must be integer pairs")
        x, y = sp.symbols("x y")
        u = _expression(inputs.get("u_terms"), x, y)
        laplacian = sp.expand(sp.diff(u, x, 2) + sp.diff(u, y, 2))
        if laplacian != 0:
            raise CandidateParseError("u is not harmonic")
        v_x = -sp.diff(u, y)
        v_y = sp.diff(u, x)
        partial = sp.integrate(v_x, x)
        g_prime = sp.expand(v_y - sp.diff(partial, y))
        if g_prime.free_symbols - {y}:
            raise CandidateParseError("Cauchy-Riemann integration failed")
        conjugate = sp.expand(partial + sp.integrate(g_prime, y))
        conjugate = sp.expand(conjugate - conjugate.subs({x: 0, y: 0}))
        if sp.expand(sp.diff(conjugate, x) - v_x) != 0:
            raise CandidateParseError("conjugate x-derivative mismatch")
        if sp.expand(sp.diff(conjugate, y) - v_y) != 0:
            raise CandidateParseError("conjugate y-derivative mismatch")
        if conjugate.subs({x: 0, y: 0}) != 0:
            raise CandidateParseError("conjugate constant is not normalized")
        conjugate_terms = _terms(conjugate, x, y)
        values = [int(u.subs({x: px, y: py})) for px, py in points]
        answer = {
            "laplacian": 0,
            "conjugate": conjugate_terms,
            "values": values,
        }
        steps = (
            step_text("laplacian", value=0),
            step_text("harmonic_conjugate", value=conjugate_terms),
            step_text("boundary_values", value=values),
        )
        return answer, steps
