from __future__ import annotations

import json
import random
from fractions import Fraction
from math import gcd
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _linear_program_steps(
    a: int,
    b: int,
    c: int,
    p: int,
    q: int,
) -> tuple[str, ...]:
    vertices = [
        (Fraction(0), Fraction(0)),
        (Fraction(c, a), Fraction(0)),
        (Fraction(0), Fraction(c, b)),
    ]
    values = [p * x + q * y for x, y in vertices]
    best_index = max(range(len(vertices)), key=lambda index: values[index])
    x, y = vertices[best_index]
    return (
        step_text(
            "feasible_vertices",
            vertices=[
                {
                    "x": str(vertex_x),
                    "y": str(vertex_y),
                    "objective": str(value),
                }
                for (vertex_x, vertex_y), value in zip(vertices, values, strict=True)
            ],
        ),
        step_text(
            "optimal_vertex",
            x=str(x),
            y=str(y),
            objective=str(values[best_index]),
        ),
    )


def linear_program_structure_key(a: int, b: int, c: int, p: int, q: int) -> str:
    constraint_divisor = gcd(gcd(abs(a), abs(b)), abs(c))
    objective_divisor = gcd(abs(p), abs(q))
    normalized = (
        a // constraint_divisor,
        b // constraint_divisor,
        c // constraint_divisor,
        p // objective_divisor,
        q // objective_divisor,
    )
    return (
        f"lp_triangle:a={normalized[0]}:b={normalized[1]}:"
        f"c={normalized[2]}:p={normalized[3]}:q={normalized[4]}"
    )


@register_generator
class LinearProgramGenerator:
    generator_id = "msc90_linear_program_v1"
    verifier_id = "msc90_linear_program_verifier_v1"
    msc_codes = ("90C05",)
    msc_primary = "90"
    branch_name = "linear_programming"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc90_linear_program_family"
    seed_scope = "msc90_linear_program_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 2 + difficulty
        a = rng.randint(1, bound)
        b = rng.randint(1, bound)
        c = rng.randint(1, bound * 2)
        p = rng.randint(1, bound)
        q = rng.randint(1, bound)
        vertices = [
            (Fraction(0), Fraction(0)),
            (Fraction(c, a), Fraction(0)),
            (Fraction(0), Fraction(c, b)),
        ]
        values = [p * x + q * y for x, y in vertices]
        best_index = max(range(len(vertices)), key=lambda index: values[index])
        x, y = vertices[best_index]
        objective = values[best_index]
        spec = {
            "spec_version": 1,
            "task_type": "linear_program_triangle",
            "inputs": {"a": a, "b": b, "c": c, "p": p, "q": q},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["x", "y", "objective"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {"x": str(x), "y": str(y), "objective": str(objective)},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = linear_program_structure_key(a, b, c, p, q)
        return spec, answer, _linear_program_steps(a, b, c, p, q), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Maximize {values['p']}*x + {values['q']}*y subject to x >= 0, "
            f"y >= 0, and {values['a']}*x + {values['b']}*y <= {values['c']}. "
            "Return a JSON object with x, y, and the optimal objective value."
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
class LinearProgramWordProblemGenerator(LinearProgramGenerator):
    generator_id = "msc90_linear_program_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A workshop can make x units of product A and y units of product B. "
            f"Resource limits give {values['a']}*x + {values['b']}*y <= {values['c']}, "
            "with x, y >= 0. "
            f"Each unit of A earns {values['p']} and each unit of B earns {values['q']}. "
            "Find the optimal production plan and maximum profit. Return a JSON "
            "object with keys x, y, and objective; x and y are the production "
            "amounts and objective is the maximum profit, all exact rationals."
        )
