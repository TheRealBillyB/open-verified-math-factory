from __future__ import annotations

import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _measure_steps(intervals: list[tuple[int, int]]) -> tuple[str, ...]:
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    lengths = [end - start for start, end in merged]
    return (
        step_text("merge_intervals", intervals=[list(item) for item in intervals], merged=merged),
        step_text("interval_lengths", intervals=merged, lengths=lengths),
        step_text("measure_sum", lengths=lengths, measure=sum(lengths)),
    )


def _union_measure(intervals: list[tuple[int, int]]) -> int:
    total = 0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + current_end - current_start


@register_generator
class IntervalUnionMeasureGenerator:
    generator_id = "msc28_interval_union_measure_v1"
    verifier_id = "msc28_interval_union_measure_verifier_v1"
    msc_codes = ("28A12",)
    msc_primary = "28"
    branch_name = "measure_integration"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc28_interval_union_measure_family"
    seed_scope = "msc28_interval_union_measure_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        count = 1 + difficulty // 2
        bound = 3 + difficulty
        intervals = []
        for _ in range(count):
            start = rng.randint(-bound, bound)
            end = start + rng.randint(1, 2 + difficulty // 2)
            intervals.append([start, end])
        intervals.sort()
        measure = _union_measure([(start, end) for start, end in intervals])
        spec = {
            "spec_version": 1,
            "task_type": "interval_union_measure",
            "inputs": {"intervals": intervals},
            "answer_schema": {"kind": "exact_int", "minimum": 0},
        }
        structure_key = (
            f"interval_union_measure:intervals={tuple((start, end) for start, end in intervals)}"
        )
        return spec, str(measure), _measure_steps(intervals), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        intervals = spec["inputs"]["intervals"]
        interval_text = ", ".join(f"[{start}, {end}]" for start, end in intervals)
        return (
            f"Find the Lebesgue measure of the union of {interval_text} on the "
            "real line. Return an exact integer."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="exact_int",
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
class IntervalUnionMeasureWordProblemGenerator(IntervalUnionMeasureGenerator):
    generator_id = "msc28_interval_union_measure_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        intervals = spec["inputs"]["intervals"]
        interval_text = ", ".join(f"[{start}, {end}]" for start, end in intervals)
        return (
            "Sensors cover the following closed intervals of a road: "
            f"{interval_text}. Find the total length of road covered, counting "
            "overlaps only once, as an exact integer."
        )
