from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..models import RawProblem


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else str(value)


def _monomial_body(magnitude: int, power: int, variable: str) -> str:
    if power == 0:
        return str(magnitude)
    if power == 1:
        return variable if magnitude == 1 else f"{magnitude}*{variable}"
    base = f"{variable}**{power}"
    return base if magnitude == 1 else f"{magnitude}*{base}"


def join_signed_terms(terms: list[str]) -> str:
    if not terms:
        return "0"
    rendered = terms[0]
    for term in terms[1:]:
        if term.startswith("-"):
            rendered += f" - {term[1:]}"
        else:
            rendered += f" + {term}"
    return rendered


def polynomial_text(coefficients: list[int], variable: str = "x") -> str:
    terms = []
    for power, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        body = _monomial_body(abs(coefficient), power, variable)
        terms.append(body if coefficient > 0 else f"-{body}")
    return join_signed_terms(terms)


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
