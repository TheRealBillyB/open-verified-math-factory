from __future__ import annotations

import json
import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _game_steps(matrix: list[list[int]]) -> tuple[str, ...]:
    row_minima = [min(row) for row in matrix]
    column_maxima = [max(matrix[row][column] for row in range(2)) for column in range(2)]
    value = max(row_minima)
    return (
        step_text(
            "row_minima_column_maxima",
            row_minima=row_minima,
            column_maxima=column_maxima,
            maximin=value,
            minimax=min(column_maxima),
        ),
        step_text(
            "saddle_point",
            value=value,
            row=row_minima.index(value),
            column=column_maxima.index(value),
        ),
    )


@register_generator
class ZeroSumGameGenerator:
    generator_id = "msc91_zero_sum_saddle_v1"
    verifier_id = "msc91_zero_sum_saddle_verifier_v1"
    msc_codes = ("91A05",)
    msc_primary = "91"
    branch_name = "game_theory"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc91_zero_sum_saddle_family"
    seed_scope = "msc91_zero_sum_saddle_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 1 + difficulty
        matrix = None
        value = 0
        row_index = 0
        column_index = 0
        for _ in range(100):
            candidate = [
                [rng.randint(-bound, bound), rng.randint(-bound, bound)],
                [rng.randint(-bound, bound), rng.randint(-bound, bound)],
            ]
            row_minima = [min(row) for row in candidate]
            column_maxima = [max(candidate[row][column] for row in range(2)) for column in range(2)]
            maximin = max(row_minima)
            minimax = min(column_maxima)
            if maximin == minimax:
                matrix = candidate
                value = maximin
                row_index = row_minima.index(value)
                column_index = column_maxima.index(value)
                break
        if matrix is None:
            matrix = [[1, 1], [1, 1]]
            value = 1
            row_index = 0
            column_index = 0
        spec = {
            "spec_version": 1,
            "task_type": "zero_sum_saddle",
            "inputs": {"payoff": matrix},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["value", "row", "column"],
            },
        }
        answer = json.dumps(
            {"value": value, "row": row_index, "column": column_index},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"zero_sum_saddle:matrix={tuple(tuple(row) for row in matrix)}"
        return spec, answer, _game_steps(matrix), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["payoff"]
        return (
            f"In the zero-sum matrix game {matrix}, the row player maximizes and "
            "the column player minimizes. Find a saddle point and its value. "
            "Return a JSON object with value, row, and column (0-indexed)."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class ZeroSumGameWordProblemGenerator(ZeroSumGameGenerator):
    generator_id = "msc91_zero_sum_saddle_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["payoff"]
        return (
            "Two players choose one of two strategies. The row player's payoff "
            f"matrix is {matrix}; the column player's payoff is its negative. "
            "Find the saddle-point strategies and value. Return a JSON object "
            "with keys value, row, and column; row and column are 0-based indices."
        )
