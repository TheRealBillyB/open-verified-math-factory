from __future__ import annotations

import json
import random

from sympy import Matrix

from ..dedup import canonical_sympy_structure
from ..models import RawProblem
from ..registry import register_generator


@register_generator
class LinearSystemGenerator:
    generator_id = "msc15_linear_system_v1"
    verifier_id = "msc15_linear_system_verifier_v1"
    msc_codes = ("15A06",)
    msc_primary = "15A06"
    branch_name = "linear_algebra"
    difficulty_range = (1, 10)

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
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
        problem = (
            "Solve A x = b over the rationals, where "
            f"A = {matrix_to_json(matrix)} and b = {matrix_to_json(rhs)}. "
            "Return x as a JSON column matrix."
        )
        steps = (
            f"det(A) = {matrix.det()}; since it is nonzero, A x = b has a unique solution.",
            f"A^(-1) b = {answer}",
        )
        structure_key = f"linear_system:size={size}:matrix={canonical_sympy_structure(matrix)}"
        return RawProblem(
            problem=problem,
            final_answer=answer,
            answer_format="matrix",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            solution_steps=steps,
            structure_key=structure_key,
        )


def matrix_to_json(matrix: Matrix) -> str:
    return json.dumps(
        [[int(value) for value in row] for row in matrix.tolist()],
        separators=(",", ":"),
    )
