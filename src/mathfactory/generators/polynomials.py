from __future__ import annotations

import json
import random
from collections import Counter
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


@register_generator
class PolynomialRootsGenerator:
    generator_id = "msc13_polynomial_roots_v1"
    verifier_id = "msc13_polynomial_roots_verifier_v1"
    msc_codes = ("13A05",)
    msc_primary = "13"
    branch_name = "polynomial_roots"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc13_polynomial_roots_family"
    seed_scope = "msc13_polynomial_roots_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 2 + min(3, difficulty // 3)
        roots = [rng.randint(-5, 5) for _ in range(degree)]
        leading_coefficient = rng.randint(1, 3)
        x = sp.Symbol("x")
        expression = sp.expand(leading_coefficient * sp.prod(x - root for root in roots))
        spec = {
            "spec_version": 1,
            "task_type": "polynomial_roots",
            "domain": {"variable": "x", "coefficients": "integer"},
            "inputs": {
                "expression": sp.sstr(expression),
                "degree": degree,
            },
            "answer_schema": {
                "kind": "json_list",
                "length": degree,
                "elements": "integer",
            },
        }
        answer = json.dumps(sorted(roots), separators=(",", ":"))
        structure_key = f"polynomial_roots:degree={degree}:roots={tuple(sorted(roots))}"
        factor_data = [
            {
                "factor": sp.sstr(x - root),
                "root": root,
                "multiplicity": multiplicity,
            }
            for root, multiplicity in sorted(Counter(roots).items())
        ]
        steps = (
            step_text(
                "polynomial_factorization",
                leading_coefficient=leading_coefficient,
                factors=factor_data,
            ),
            step_text(
                "root_substitution",
                substitutions=[
                    {
                        "root": root,
                        "value": sp.sstr(sp.expand(expression.subs(x, root))),
                    }
                    for root in sorted(Counter(roots))
                ],
                roots=sorted(roots),
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        expression = spec["inputs"]["expression"]
        degree = spec["inputs"]["degree"]
        return (
            f"Find all {degree} real roots, counted with multiplicity, of "
            f"p(x) = {expression}. Return a JSON list of integers."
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
class PolynomialRootsWordProblemGenerator(PolynomialRootsGenerator):
    generator_id = "msc13_polynomial_roots_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        expression = spec["inputs"]["expression"]
        return (
            "A polynomial models a sequence of crossings. Determine every real "
            f"zero, including repeated zeros, of p(x) = {expression}. "
            "Return a JSON list of integers."
        )
