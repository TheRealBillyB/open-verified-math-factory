from __future__ import annotations

import json
import random
from typing import Any

from sympy import Matrix

from ..dedup import canonical_sympy_structure
from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


@register_generator
class LinearSystemGenerator:
    generator_id = "msc15_linear_system_v1"
    verifier_id = "msc15_linear_system_verifier_v1"
    msc_codes = ("15A06",)
    msc_primary = "15A06"
    branch_name = "linear_algebra"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc15_linear_system_family"
    seed_scope = "msc15_linear_system_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + int(difficulty >= 5) + int(difficulty >= 9)
        bound = 2 + difficulty
        solution = Matrix([rng.randint(-bound, bound) for _ in range(size)])

        matrix = None
        for _ in range(100):
            candidate = Matrix(
                size,
                size,
                lambda row, column: rng.randint(-bound, bound),
            )
            if candidate.det() != 0:
                matrix = candidate
                break
        if matrix is None:
            matrix = Matrix.diag(*([bound + 1] * size))

        rhs = matrix * solution
        answer = matrix_to_json(solution)
        steps = (
            step_text(
                "determinant",
                determinant=int(matrix.det()),
                nonzero=True,
            ),
            step_text(
                "inverse_solution",
                solution=matrix_to_python(solution),
            ),
        )
        spec = {
            "spec_version": 1,
            "task_type": "solve_linear_system",
            "domain": {
                "coefficients": "integer",
                "unknowns": "rational",
            },
            "inputs": {
                "A": matrix_to_python(matrix),
                "b": matrix_to_python(rhs),
            },
            "answer_schema": {
                "kind": "matrix",
                "rows": size,
                "columns": 1,
                "elements": "rational",
            },
        }
        structure_key = f"linear_system:size={size}:matrix={canonical_sympy_structure(matrix)}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return (
            "Solve A x = b over the rationals, where "
            f"A = {json.dumps(spec['inputs']['A'], separators=(',', ':'))} and "
            f"b = {json.dumps(spec['inputs']['b'], separators=(',', ':'))}. "
            "Return x as a JSON column matrix."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="matrix",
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
class LinearSystemWordProblemGenerator(LinearSystemGenerator):
    generator_id = "msc15_linear_system_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        size = int(spec["answer_schema"]["rows"])
        matrix_a = json.dumps(spec["inputs"]["A"], separators=(",", ":"))
        vector_b = json.dumps(spec["inputs"]["b"], separators=(",", ":"))
        return (
            f"A mixing process has {size} unknown quantities x. Its balance "
            f"equations are A x = b with A = {matrix_a} and b = {vector_b}. "
            "Determine the exact rational vector x. Return x as a JSON column matrix "
            f"with {size} rows and 1 column, of the form "
            "[[x1], [x2], ...], with no additional keys."
        )


def matrix_to_python(matrix: Matrix) -> list[list[int]]:
    return [[int(value) for value in row] for row in matrix.tolist()]


def matrix_to_json(matrix: Matrix) -> str:
    return json.dumps(matrix_to_python(matrix), separators=(",", ":"))
