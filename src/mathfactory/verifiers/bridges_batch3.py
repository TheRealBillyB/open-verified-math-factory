from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expressions_equivalent,
    parse_exact_rational,
    parse_json_answer,
    parse_sympy_expression,
)
from .spec_base import SpecVerifierBase


def _fraction(value: object) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError("boolean is not a rational")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise CandidateParseError("invalid rational") from exc
    raise CandidateParseError("expected a rational")


def _exact_constant(value: object) -> sp.Expr:
    if isinstance(value, bool):
        raise CandidateParseError("boolean is not an exact constant")
    if isinstance(value, int):
        return sp.Integer(value)
    if not isinstance(value, str):
        raise CandidateParseError("expected an exact constant string")
    expression = parse_sympy_expression(value)
    if expression.free_symbols:
        raise CandidateParseError("expected an exact constant")
    return expression


def _merge(intervals: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
    if not intervals:
        return []
    merged = [intervals[0]]
    for left, right in intervals[1:]:
        current_left, current_right = merged[-1]
        if left <= current_right:
            merged[-1] = (current_left, max(current_right, right))
        else:
            merged.append((left, right))
    return merged


@register_verifier
class StepDensityProbabilityVerifier(SpecVerifierBase):
    verifier_id = "msc28_60_step_density_probability_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        breakpoints, weights, events = self._parse_spec(spec)
        candidate = parse_exact_rational(candidate_answer)
        normalizer = sum(
            weight * (breakpoints[index + 1] - breakpoints[index])
            for index, weight in enumerate(weights)
        )
        if normalizer <= 0:
            raise CandidateParseError("density must have positive total mass")
        merged_events = _merge(events)
        event_measure = Fraction(0)
        for index, weight in enumerate(weights):
            left_bin = breakpoints[index]
            right_bin = breakpoints[index + 1]
            for event_left, event_right in merged_events:
                overlap = min(right_bin, event_right) - max(left_bin, event_left)
                if overlap > 0:
                    event_measure += weight * overlap
        expected = event_measure / normalizer
        if candidate != expected:
            raise CandidateParseError("candidate does not match the exact probability")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("density_normalized", "event_measure_verified"),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[list[Fraction], list[int], list[tuple[Fraction, Fraction]]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "step_density_probability":
            raise CandidateParseError("unexpected task_type for step-density verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_breakpoints = inputs.get("breakpoints")
        raw_weights = inputs.get("weights")
        raw_events = inputs.get("events")
        if (
            not isinstance(raw_breakpoints, list)
            or not 2 <= len(raw_breakpoints) <= 12
            or not isinstance(raw_weights, list)
            or len(raw_weights) != len(raw_breakpoints) - 1
            or not isinstance(raw_events, list)
            or not 1 <= len(raw_events) <= 8
        ):
            raise CandidateParseError("invalid step-density dimensions")
        breakpoints = [_fraction(value) for value in raw_breakpoints]
        if breakpoints[0] != 0 or breakpoints[-1] != 1:
            raise CandidateParseError("density must span [0, 1]")
        if any(right <= left for left, right in zip(breakpoints, breakpoints[1:], strict=False)):
            raise CandidateParseError("breakpoints must be strictly increasing")
        if any(
            isinstance(weight, bool) or not isinstance(weight, int) or not 1 <= weight <= 100
            for weight in raw_weights
        ):
            raise CandidateParseError("weights must be positive integers")
        events = []
        for raw in raw_events:
            if not isinstance(raw, list) or len(raw) != 2:
                raise CandidateParseError("each event must be [left, right]")
            left, right = (_fraction(value) for value in raw)
            if not 0 <= left < right <= 1:
                raise CandidateParseError("events must be subintervals of [0, 1]")
            events.append((left, right))
        return breakpoints, list(raw_weights), sorted(events)


@register_verifier
class ResidueTrigIntegralVerifier(SpecVerifierBase):
    verifier_id = "msc30_42_residue_trig_integral_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        offset, amplitude, pole_order = self._parse_spec(spec)
        candidate = parse_sympy_expression(candidate_answer)
        if candidate.free_symbols:
            raise CandidateParseError("integral value must be an exact constant")
        if amplitude == 0:
            expected = 2 * sp.pi / offset**pole_order
        else:
            parameter = sp.Symbol("A")
            base = 2 * sp.pi / sp.sqrt(parameter**2 - amplitude**2)
            expected = (
                (-1) ** (pole_order - 1)
                / sp.factorial(pole_order - 1)
                * sp.diff(base, parameter, pole_order - 1)
            ).subs(parameter, offset)
        if not expressions_equivalent(candidate, expected):
            raise CandidateParseError("candidate does not match the exact trig integral")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("unit_circle_residue_identified", "parameter_integral_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "residue_trig_integral":
            raise CandidateParseError("unexpected task_type for residue-integral verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        offset = inputs.get("offset")
        amplitude = inputs.get("amplitude")
        pole_order = inputs.get("pole_order")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or not 1 <= offset <= 100
            or isinstance(amplitude, bool)
            or not isinstance(amplitude, int)
            or not 0 <= amplitude < offset
        ):
            raise CandidateParseError("require 0 <= amplitude < offset")
        if (
            isinstance(pole_order, bool)
            or not isinstance(pole_order, int)
            or not 1 <= pole_order <= 6
        ):
            raise CandidateParseError("pole_order must be from 1 to 6")
        return offset, amplitude, pole_order


@register_verifier
class GaussBonnetBridgeVerifier(SpecVerifierBase):
    verifier_id = "msc53_55_gauss_bonnet_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        vertices, edges, faces, curvature = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "area",
            "euler_characteristic",
            "genus",
            "betti_numbers",
        }:
            raise CandidateParseError(
                "candidate must contain area, euler_characteristic, genus, and betti_numbers"
            )
        area = _exact_constant(candidate["area"])
        if any(
            isinstance(candidate[key], bool) or not isinstance(candidate[key], int)
            for key in ("euler_characteristic", "genus")
        ):
            raise CandidateParseError("Euler characteristic and genus must be integers")
        betti = candidate["betti_numbers"]
        if (
            not isinstance(betti, list)
            or len(betti) != 3
            or any(isinstance(value, bool) or not isinstance(value, int) for value in betti)
        ):
            raise CandidateParseError("betti_numbers must be three integers")
        if 3 * faces != 2 * edges:
            raise CandidateParseError("faces and edges do not form a closed triangulation")
        euler = vertices - edges + faces
        if euler > 2 or euler % 2 or euler == 0:
            raise CandidateParseError("task requires a non-zero Euler characteristic")
        if sp.simplify(curvature).is_zero:
            raise CandidateParseError("curvature must be nonzero for this task")
        if not sp.simplify(area).is_positive:
            raise CandidateParseError("surface area must be positive")

        expected_area = sp.simplify(2 * sp.pi * euler / curvature)
        if not expressions_equivalent(area, expected_area):
            raise CandidateParseError("area does not satisfy Gauss-Bonnet")
        genus = (2 - euler) // 2
        expected = {
            "euler_characteristic": euler,
            "genus": genus,
            "betti_numbers": [1, 2 * genus, 1],
        }
        supplied = {
            "euler_characteristic": candidate["euler_characteristic"],
            "genus": candidate["genus"],
            "betti_numbers": candidate["betti_numbers"],
        }
        if supplied != expected:
            raise CandidateParseError("candidate has incorrect surface invariants")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("gauss_bonnet_area_verified", "euler_genus_betti_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, sp.Expr]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "gauss_bonnet_surface":
            raise CandidateParseError("unexpected task_type for Gauss-Bonnet verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        if not all(inputs.get(key) is True for key in ("connected", "closed", "orientable")):
            raise CandidateParseError("surface must be connected, closed, orientable")
        values = []
        for key in ("vertices", "edges", "faces"):
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100_000:
                raise CandidateParseError(f"{key} must be a positive integer")
            values.append(value)
        curvature_text = inputs.get("gaussian_curvature")
        if not isinstance(curvature_text, str):
            raise CandidateParseError("curvature must be an exact expression")
        curvature = parse_sympy_expression(curvature_text)
        if curvature.free_symbols:
            raise CandidateParseError("curvature must be constant")
        return values[0], values[1], values[2], curvature
