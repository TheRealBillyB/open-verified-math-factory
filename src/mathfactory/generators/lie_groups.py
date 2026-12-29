from __future__ import annotations

import random
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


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


@register_generator
class HeisenbergGroupGenerator(L3SpecGenerator):
    generator_id = "msc22_heisenberg_group_v1"
    verifier_id = "msc22_heisenberg_group_verifier_v1"
    msc_codes = ("22E60", "22E15")
    msc_primary = "22"
    branch_name = "topological_lie_groups"
    framing_type = "symbolic"
    structure_family = "msc22_heisenberg_group_family"
    seed_scope = "msc22_heisenberg_group_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        dimension = 1 + difficulty // 4
        bound = 8 + 4 * difficulty
        first = [rng.randint(-bound, bound) for _ in range(2 * dimension + 1)]
        second = [rng.randint(-bound, bound) for _ in range(2 * dimension + 1)]
        product = _multiply(first, second)
        first_inverse = _inverse(first)
        second_inverse = _inverse(second)
        commutator = _multiply(_multiply(product, first_inverse), second_inverse)
        spec = {
            "spec_version": 1,
            "task_type": "heisenberg_group",
            "inputs": {"first": first, "second": second},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "product",
                    "first_inverse",
                    "second_inverse",
                    "commutator",
                ],
            },
        }
        answer = json_answer(
            {
                "product": product,
                "first_inverse": first_inverse,
                "second_inverse": second_inverse,
                "commutator": commutator,
            }
        )
        steps = (
            step_text("group_product", value=product),
            step_text("first_inverse", value=first_inverse),
            step_text("second_inverse", value=second_inverse),
            step_text("commutator", value=commutator),
        )
        structure_key = f"heisenberg:first={tuple(first)}:second={tuple(second)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        first = spec["inputs"]["first"]
        second = spec["inputs"]["second"]
        dimension = (len(first) - 1) // 2
        return (
            f"In the integer Heisenberg group H_{2 * dimension + 1}, write an "
            f"element as (a_1,...,a_{dimension},b_1,...,b_{dimension},c). "
            "Multiplication is (a,b,c)(d,e,f) = (a+d,b+e,c+f+a.e), where "
            "a.e = sum_i a_i e_i. The inverse is "
            "(a,b,c)^-1 = (-a,-b,a.b-c). Given "
            f"x = {first} and y = {second}, compute xy, x^-1, y^-1, and the "
            "commutator x*y*x^-1*y^-1. Return a JSON object with keys product, "
            "first_inverse, second_inverse, and commutator, each an element "
            "list in the stated coordinate order."
        )


@register_generator
class HeisenbergGroupWordProblemGenerator(HeisenbergGroupGenerator):
    generator_id = "msc22_heisenberg_group_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        first = spec["inputs"]["first"]
        second = spec["inputs"]["second"]
        dimension = (len(first) - 1) // 2
        return (
            "A matrix Lie group calculation uses the integer Heisenberg "
            f"group H_{2 * dimension + 1}. Elements are "
            f"(a_1,...,a_{dimension},b_1,...,b_{dimension},c), with "
            "(a,b,c)(d,e,f) = (a+d,b+e,c+f+a.e), dot product a.e, and "
            "(a,b,c)^-1 = (-a,-b,a.b-c). For "
            f"x = {first} and y = {second}, find xy, both inverses, and "
            "x*y*x^-1*y^-1. Return JSON with keys product, first_inverse, "
            "second_inverse, and commutator, using the same coordinate order."
        )
