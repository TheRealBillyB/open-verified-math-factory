from __future__ import annotations

from collections.abc import Mapping, Sequence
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


def _component_expression(terms: object) -> sp.Expr:
    if not isinstance(terms, list):
        raise CandidateParseError("component must be a term list")
    x, y, z = sp.symbols("x y z")
    expression = sp.Integer(0)
    for term in terms:
        if not isinstance(term, list) or len(term) != 2:
            raise CandidateParseError("term must be [coefficient, powers]")
        coefficient, powers = term
        if (
            isinstance(coefficient, bool)
            or not isinstance(coefficient, int)
            or not -1000 <= coefficient <= 1000
            or not isinstance(powers, list)
            or len(powers) != 3
            or any(
                isinstance(power, bool) or not isinstance(power, int) or not 0 <= power <= 8
                for power in powers
            )
        ):
            raise CandidateParseError("invalid monomial term")
        expression += coefficient * x ** powers[0] * y ** powers[1] * z ** powers[2]
    return expression


@register_verifier
class VectorFieldDivCurlVerifier(SpecVerifierBase):
    verifier_id = "msc78_vector_field_div_curl_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        fields = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "divergence",
            "curl",
        }:
            raise CandidateParseError("candidate must contain divergence and curl")
        divergence = parse_sympy_expression(candidate["divergence"])
        raw_curl = candidate["curl"]
        if not isinstance(raw_curl, list) or len(raw_curl) != 3:
            raise CandidateParseError("curl must contain three expressions")
        curl = [parse_sympy_expression(value) for value in raw_curl]
        x, y, z = sp.symbols("x y z")
        allowed = {x, y, z}
        if not divergence.free_symbols.issubset(allowed) or any(
            not value.free_symbols.issubset(allowed) for value in curl
        ):
            raise CandidateParseError("field expressions may only use x, y, z")
        expected_divergence = sp.diff(fields[0], x) + sp.diff(fields[1], y) + sp.diff(fields[2], z)
        expected_curl = [
            sp.diff(fields[2], y) - sp.diff(fields[1], z),
            sp.diff(fields[0], z) - sp.diff(fields[2], x),
            sp.diff(fields[1], x) - sp.diff(fields[0], y),
        ]
        if not expressions_equivalent(divergence, expected_divergence):
            raise CandidateParseError("incorrect divergence")
        for supplied, expected in zip(curl, expected_curl, strict=True):
            if not expressions_equivalent(supplied, expected):
                raise CandidateParseError("incorrect curl component")
        expected_steps = (
            step_text(
                "divergence_terms",
                terms=[
                    sp.sstr(sp.expand(sp.diff(fields[0], x))),
                    sp.sstr(sp.expand(sp.diff(fields[1], y))),
                    sp.sstr(sp.expand(sp.diff(fields[2], z))),
                ],
            ),
            step_text(
                "divergence",
                value=sp.sstr(sp.expand(expected_divergence)),
            ),
            step_text(
                "curl",
                value=[sp.sstr(sp.expand(component)) for component in expected_curl],
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("divergence_verified", "curl_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[sp.Expr]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "vector_field_div_curl":
            raise CandidateParseError("unexpected task_type for field verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        components = inputs.get("components")
        if not isinstance(components, list) or len(components) != 3:
            raise CandidateParseError("components must contain P, Q, R")
        return [_component_expression(terms) for terms in components]
