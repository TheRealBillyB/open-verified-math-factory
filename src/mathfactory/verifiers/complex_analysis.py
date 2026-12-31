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


@register_verifier
class ComplexResidueVerifier(SpecVerifierBase):
    verifier_id = "msc30_complex_residue_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        center, pole_order, rate, coefficients = self._parse_spec(spec)
        candidate = parse_sympy_expression(candidate_answer)
        if candidate.free_symbols:
            raise CandidateParseError("residue must be an exact constant")
        w = sp.Symbol("w")
        polynomial = sum(
            coefficient * (w + center) ** exponent
            for exponent, coefficient in enumerate(coefficients)
        )
        series = sp.series(
            polynomial * sp.exp(rate * w),
            w,
            0,
            pole_order,
        ).removeO()
        expanded = sp.expand(series)
        pole_terms = [
            {
                "power": power - pole_order,
                "coefficient": sp.sstr(sp.simplify(expanded.coeff(w, power))),
            }
            for power in range(pole_order)
        ]
        expected = sp.simplify(expanded.coeff(w, pole_order - 1))
        if not expressions_equivalent(candidate, expected):
            raise CandidateParseError("candidate does not match the Laurent coefficient")
        expected_steps = (
            step_text("pole_terms", terms=pole_terms),
            step_text("residue", power=-1, value=sp.sstr(expected)),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("laurent_expansion_computed", "residue_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "complex_residue":
            raise CandidateParseError("unexpected task_type for residue verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        center = inputs.get("center")
        pole_order = inputs.get("pole_order")
        rate = inputs.get("rate")
        coefficients = inputs.get("numerator_coefficients")
        if isinstance(center, bool) or not isinstance(center, int) or not -20 <= center <= 20:
            raise CandidateParseError("center must be a bounded integer")
        if (
            isinstance(pole_order, bool)
            or not isinstance(pole_order, int)
            or not 1 <= pole_order <= 8
        ):
            raise CandidateParseError("pole_order must be from 1 to 8")
        if isinstance(rate, bool) or not isinstance(rate, int) or not -20 <= rate <= 20:
            raise CandidateParseError("rate must be a bounded integer")
        if (
            not isinstance(coefficients, list)
            or not 1 <= len(coefficients) <= 6
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in coefficients
            )
            or coefficients[-1] == 0
        ):
            raise CandidateParseError("numerator must have nonzero leading coefficient")
        return center, pole_order, rate, list(coefficients)
