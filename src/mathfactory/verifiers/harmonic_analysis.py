from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text


def _convolution(first: list[int], second: list[int]) -> list[int]:
    size = len(first)
    return [
        sum(first[index] * second[(mode - index) % size] for index in range(size))
        for mode in range(size)
    ]


def _autocorrelation(values: list[int]) -> list[int]:
    size = len(values)
    return [
        sum(values[index] * values[(index + shift) % size] for index in range(size))
        for shift in range(size)
    ]


@register_verifier
class CyclicHarmonicVerifier(L3SpecVerifierBase):
    verifier_id = "msc43_cyclic_harmonic_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "cyclic_harmonic":
            raise CandidateParseError("unexpected task_type for harmonic verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        first = inputs.get("first")
        second = inputs.get("second")
        if (
            not isinstance(first, list)
            or not isinstance(second, list)
            or len(first) != len(second)
            or not 2 <= len(first) <= 32
            or any(
                isinstance(value, bool) or not isinstance(value, int) for value in [*first, *second]
            )
        ):
            raise CandidateParseError("cyclic inputs must be equal integer lists")
        size = len(first)
        convolution = _convolution(first, second)
        autocorrelation = _autocorrelation(first)
        plancherel = size * sum(value * value for value in first)
        orthogonality = [
            [size if row == column else 0 for column in range(size)] for row in range(size)
        ]
        if autocorrelation[0] != sum(value * value for value in first):
            raise CandidateParseError("autocorrelation/Plancherel identity failed")
        answer = {
            "convolution": convolution,
            "autocorrelation": autocorrelation,
            "plancherel_energy": plancherel,
            "character_orthogonality": orthogonality,
        }
        steps = (
            step_text("cyclic_convolution", value=convolution),
            step_text("autocorrelation", value=autocorrelation),
            step_text("plancherel_energy", value=plancherel),
            step_text("character_orthogonality", value=orthogonality),
        )
        return answer, steps
