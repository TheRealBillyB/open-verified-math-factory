from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..models import RawProblem


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else str(value)


class L2SpecGenerator:
    """Shared deterministic L2 generator contract for Wave 2 families."""

    generator_id: str = ""
    verifier_id: str = ""
    msc_codes: tuple[str, ...] = ()
    msc_primary: str = ""
    branch_name: str = ""
    difficulty_range: tuple[int, int] = (1, 10)
    framing_type: str = "symbolic"
    answer_format: str = "json"
    structure_family: str = ""
    seed_scope: str = ""

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        raise NotImplementedError

    def _render(self, spec: dict[str, Any]) -> str:
        raise NotImplementedError

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format=self.answer_format,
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
