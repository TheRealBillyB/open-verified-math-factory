from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import factorial
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expressions_equivalent,
    parse_sympy_expression,
)
from .spec_base import SpecVerifierBase


@register_verifier
class LaplaceTransformVerifier(SpecVerifierBase):
    verifier_id = "msc44_laplace_transform_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        coefficients, kind, a, b = self._parse_spec(spec)
        s = sp.Symbol("s")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({s}):
            raise CandidateParseError("transform must be an expression in s")
        if kind == "polynomial":
            expected = sum(
                coefficient * factorial(power) / s ** (power + 1)
                for power, coefficient in enumerate(coefficients)
            )
        elif kind == "exp":
            expected = sum(
                coefficient * factorial(power) / (s - a) ** (power + 1)
                for power, coefficient in enumerate(coefficients)
            )
        else:
            base = (
                b / ((s - a) ** 2 + b**2) if kind == "exp_sin" else (s - a) / ((s - a) ** 2 + b**2)
            )
            expected = sum(
                coefficient * (-1) ** power * sp.diff(base, s, power)
                for power, coefficient in enumerate(coefficients)
            )
        if not expressions_equivalent(candidate, expected):
            raise CandidateParseError("candidate is not the Laplace transform")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("transform_constructed", "symbolic_equivalence_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[int], str, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "laplace_transform":
            raise CandidateParseError("unexpected task_type for Laplace verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        coefficients = inputs.get("coefficients")
        kind = inputs.get("kind")
        a = inputs.get("a")
        b = inputs.get("b")
        if (
            not isinstance(coefficients, list)
            or not 1 <= len(coefficients) <= 6
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in coefficients
            )
            or coefficients[-1] == 0
        ):
            raise CandidateParseError("coefficients must be a bounded polynomial")
        if kind not in {"polynomial", "exp", "exp_sin", "exp_cos"}:
            raise CandidateParseError("unsupported transform kind")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
            raise CandidateParseError("a and b must be integers")
        if kind == "polynomial" and (a != 0 or b != 0):
            raise CandidateParseError("polynomial transform must have a=b=0")
        if kind == "exp" and b != 0:
            raise CandidateParseError("exponential transform must have b=0")
        if kind in {"exp_sin", "exp_cos"} and b <= 0:
            raise CandidateParseError("trigonometric transform needs positive b")
        return list(coefficients), kind, a, b
