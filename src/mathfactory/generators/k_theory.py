from __future__ import annotations

import math
import random
from itertools import combinations
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


def _determinant_gcd(matrix: list[list[int]], rank: int) -> int:
    result = 0
    for rows in combinations(range(len(matrix)), rank):
        minor = sp.Matrix(matrix).extract(rows, range(len(matrix[0]))).det()
        result = math.gcd(result, abs(int(minor)))
    return result


@register_generator
class FreeResolutionK0Generator(L3SpecGenerator):
    generator_id = "msc19_free_resolution_k0_v1"
    verifier_id = "msc19_free_resolution_k0_verifier_v1"
    msc_codes = ("19K39", "19K56")
    msc_primary = "19"
    branch_name = "k_theory"
    framing_type = "symbolic"
    structure_family = "msc19_free_resolution_k0_family"
    seed_scope = "msc19_free_resolution_k0_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        source_rank = 1 + difficulty // 4
        target_rank = source_rank + 1 + difficulty // 3
        bound = 2 + 2 * difficulty
        while True:
            matrix = [
                [rng.randint(-bound, bound) for _ in range(source_rank)] for _ in range(target_rank)
            ]
            if sp.Matrix(matrix).rank() == source_rank:
                break
        rank = source_rank
        k0_class = target_rank - source_rank
        determinant = _determinant_gcd(matrix, source_rank)
        spec = {
            "spec_version": 1,
            "task_type": "free_resolution_k0",
            "inputs": {"matrix": matrix},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["k0_class", "rank", "determinantal_divisor"],
            },
        }
        answer = json_answer(
            {
                "k0_class": k0_class,
                "rank": rank,
                "determinantal_divisor": determinant,
            }
        )
        steps = (
            step_text("k0_euler_class", value=k0_class),
            step_text("presentation_rank", value=rank),
            step_text("maximal_minor_gcd", value=determinant),
        )
        structure_key = f"free_resolution_k0:matrix={tuple(tuple(row) for row in matrix)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        rows = len(matrix)
        columns = len(matrix[0])
        return (
            "Over the integers, a finite free resolution has presentation "
            f"0 -> Z^{columns} --A--> Z^{rows} -> M -> 0, where A = {matrix} "
            f"is a {rows} by {columns} matrix of full column rank. Compute the "
            f"K0 Euler class [Z^{rows}]-[Z^{columns}], the rank of A, and the "
            f"gcd of all {columns} by {columns} maximal minors. Return a JSON "
            "object with keys k0_class (integer), rank (integer), and "
            "determinantal_divisor (non-negative integer)."
        )


@register_generator
class FreeResolutionK0WordProblemGenerator(FreeResolutionK0Generator):
    generator_id = "msc19_free_resolution_k0_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["matrix"]
        rows = len(matrix)
        columns = len(matrix[0])
        return (
            "A finitely presented module M has free resolution "
            f"0 -> Z^{columns} --A--> Z^{rows} -> M -> 0 with A = {matrix}. "
            f"A is {rows} by {columns} and has full column rank. Find its K0 "
            "Euler class, its rank, and the gcd of all maximal minors. Return "
            "JSON with keys k0_class, rank, and determinantal_divisor, all "
            "integers."
        )
