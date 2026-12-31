from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expression_is_zero,
    expressions_equivalent,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _expected_heat_steps(
    terms: list[tuple[int, int]],
    diffusivity: int,
) -> tuple[str, ...]:
    x = sp.Symbol("x")
    t = sp.Symbol("t")
    steps: list[str] = []
    solution = 0
    for mode, amplitude in terms:
        eigenvalue = (mode * sp.pi) ** 2
        decay_rate = diffusivity * eigenvalue
        decay = sp.exp(-decay_rate * t)
        eigenfunction = sp.sin(mode * sp.pi * x)
        term = amplitude * decay * eigenfunction
        solution += term
        steps.append(
            step_text(
                "mode_eigenvalue",
                mode=mode,
                eigenvalue=sp.sstr(eigenvalue),
                eigenfunction=sp.sstr(eigenfunction),
            )
        )
        steps.append(
            step_text(
                "mode_decay",
                mode=mode,
                amplitude=amplitude,
                decay_rate=sp.sstr(decay_rate),
                decay=sp.sstr(decay),
                term=sp.sstr(term),
            )
        )
    steps.append(step_text("superposition", solution=sp.sstr(solution)))
    return tuple(steps)


@register_verifier
class HeatEquationVerifier(SpecVerifierBase):
    verifier_id = "msc35_heat_mode_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        terms, diffusivity = self._parse_spec(spec)
        x = sp.Symbol("x")
        t = sp.Symbol("t")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({x, t}):
            raise CandidateParseError("candidate must only contain x and t")

        residual = sp.diff(candidate, t) - diffusivity * sp.diff(candidate, x, 2)
        if not expression_is_zero(residual):
            raise CandidateParseError("candidate does not satisfy the heat equation")
        for boundary in (0, 1):
            if not expression_is_zero(candidate.subs(x, boundary)):
                raise CandidateParseError("candidate violates a boundary condition")
        expected_initial = sum(amplitude * sp.sin(mode * sp.pi * x) for mode, amplitude in terms)
        if not expressions_equivalent(candidate.subs(t, 0), expected_initial):
            raise CandidateParseError("candidate does not satisfy the initial condition")
        level, step_checks = verify_optional_steps(
            steps,
            _expected_heat_steps(terms, diffusivity),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "pde_residual_zero",
                "boundary_and_initial_conditions",
                "superposition_checked",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[tuple[int, int]], int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "heat_equation_mode":
            raise CandidateParseError("unexpected task_type for heat verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        diffusivity = inputs.get("diffusivity")
        if (
            isinstance(diffusivity, bool)
            or not isinstance(diffusivity, int)
            or not 1 <= diffusivity <= 20
        ):
            raise CandidateParseError("diffusivity must be a positive integer")

        # Backward compatibility with the original single-mode spec.
        if "terms" not in inputs:
            values = []
            for key in ("amplitude", "mode"):
                value = inputs.get(key)
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise CandidateParseError(f"{key} must be a positive integer")
                values.append(value)
            return [(values[1], values[0])], diffusivity

        raw_terms = inputs.get("terms")
        if not isinstance(raw_terms, list) or not 1 <= len(raw_terms) <= 6:
            raise CandidateParseError("heat terms must be a list of length 1..6")
        terms: list[tuple[int, int]] = []
        seen_modes: set[int] = set()
        for raw in raw_terms:
            if not isinstance(raw, Mapping):
                raise CandidateParseError("each heat term must be an object")
            mode = raw.get("mode")
            amplitude = raw.get("amplitude")
            if isinstance(mode, bool) or not isinstance(mode, int) or not 1 <= mode <= 30:
                raise CandidateParseError("mode must be an integer from 1 to 30")
            if (
                isinstance(amplitude, bool)
                or not isinstance(amplitude, int)
                or not -100 <= amplitude <= 100
                or amplitude == 0
            ):
                raise CandidateParseError("amplitude must be a nonzero integer")
            if mode in seen_modes:
                raise CandidateParseError("heat modes must be distinct")
            seen_modes.add(mode)
            terms.append((mode, amplitude))
        return terms, diffusivity
