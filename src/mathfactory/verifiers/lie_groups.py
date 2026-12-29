from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text


def _dot(first: list[int], second: list[int]) -> int:
    return sum(a * b for a, b in zip(first, second, strict=True))


def _multiply(first: list[int], second: list[int]) -> list[int]:
    dimension = (len(first) - 1) // 2
    a, b, c = first[:dimension], first[dimension:-1], first[-1]
    d, e, f = second[:dimension], second[dimension:-1], second[-1]
    return [
        *[a[index] + d[index] for index in range(dimension)],
        *[b[index] + e[index] for index in range(dimension)],
        c + f + _dot(a, e),
    ]


def _inverse(element: list[int]) -> list[int]:
    dimension = (len(element) - 1) // 2
    a, b, c = element[:dimension], element[dimension:-1], element[-1]
    return [
        *[-value for value in a],
        *[-value for value in b],
        _dot(a, b) - c,
    ]


@register_verifier
class HeisenbergGroupVerifier(L3SpecVerifierBase):
    verifier_id = "msc22_heisenberg_group_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "heisenberg_group":
            raise CandidateParseError("unexpected task_type for Lie-group verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        first = inputs.get("first")
        second = inputs.get("second")
        if (
            not isinstance(first, list)
            or not isinstance(second, list)
            or len(first) != len(second)
            or len(first) < 3
            or len(first) % 2 == 0
            or any(
                isinstance(value, bool) or not isinstance(value, int) for value in [*first, *second]
            )
        ):
            raise CandidateParseError("Heisenberg elements must be odd integer lists")
        product = _multiply(first, second)
        first_inverse = _inverse(first)
        second_inverse = _inverse(second)
        commutator = _multiply(
            _multiply(product, first_inverse),
            second_inverse,
        )
        answer = {
            "product": product,
            "first_inverse": first_inverse,
            "second_inverse": second_inverse,
            "commutator": commutator,
        }
        steps = (
            step_text("group_product", value=product),
            step_text("first_inverse", value=first_inverse),
            step_text("second_inverse", value=second_inverse),
            step_text("commutator", value=commutator),
        )
        return answer, steps
