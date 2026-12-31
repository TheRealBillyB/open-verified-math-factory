from __future__ import annotations

import random
from math import prod
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)


@register_generator
class CrtGenerator:
    generator_id = "msc11_crt_v1"
    verifier_id = "msc11_crt_verifier_v1"
    msc_codes = ("11A07",)
    msc_primary = "11"
    branch_name = "number_theory_crt"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc11_crt_family"
    seed_scope = "msc11_crt_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        modulus_count = min(2 + difficulty // 3, 5)
        moduli = sorted(rng.sample(_PRIMES, k=modulus_count))
        residues = [rng.randrange(modulus) for modulus in moduli]
        modulus = prod(moduli)
        value = 0
        partial_products: list[int] = []
        inverses: list[int] = []
        contributions: list[int] = []
        for residue, factor in zip(residues, moduli, strict=True):
            partial = modulus // factor
            inverse = pow(partial, -1, factor)
            contribution = residue * partial * inverse
            partial_products.append(partial)
            inverses.append(inverse)
            contributions.append(contribution)
            value += contribution
        value %= modulus
        steps = (
            step_text(
                "partial_products",
                moduli=moduli,
                modulus=modulus,
                partial_products=partial_products,
            ),
            step_text(
                "partial_inverses",
                moduli=moduli,
                partial_products=partial_products,
                inverses=inverses,
            ),
            step_text(
                "reconstruction",
                residues=residues,
                contributions=contributions,
                total=sum(contributions),
                value=value,
            ),
        )
        spec = {
            "spec_version": 1,
            "task_type": "chinese_remainder",
            "inputs": {
                "moduli": moduli,
                "residues": residues,
            },
            "answer_schema": {
                "kind": "exact_int",
                "minimum": 0,
                "exclusive_modulus": modulus,
            },
        }
        structure_key = f"crt:moduli={tuple(moduli)}"
        return spec, str(value), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        moduli = spec["inputs"]["moduli"]
        residues = spec["inputs"]["residues"]
        congruences = ", ".join(
            f"x ≡ {residue} (mod {modulus})"
            for residue, modulus in zip(residues, moduli, strict=True)
        )
        return (
            f"Find the least non-negative integer x satisfying {congruences}. "
            "Return an exact integer."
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
class CrtWordProblemGenerator(CrtGenerator):
    generator_id = "msc11_crt_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        moduli = spec["inputs"]["moduli"]
        residues = spec["inputs"]["residues"]
        conditions = ", ".join(
            f"leaves remainder {residue} when divided by {modulus}"
            for residue, modulus in zip(residues, moduli, strict=True)
        )
        return (
            "A vault code is the smallest non-negative integer that "
            + conditions
            + ". What is the code?"
        )
