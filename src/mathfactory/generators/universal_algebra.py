from __future__ import annotations

import json
import random
from typing import Any

from ..registry import register_generator
from .wave2_common import L2SpecGenerator


def _properties(table: list[list[int]]) -> tuple[bool, int | None]:
    size = len(table)
    associative = all(
        table[table[a][b]][c] == table[a][table[b][c]]
        for a in range(size)
        for b in range(size)
        for c in range(size)
    )
    identities = [
        element
        for element in range(size)
        if all(
            table[element][value] == value and table[value][element] == value
            for value in range(size)
        )
    ]
    return associative, identities[0] if len(identities) == 1 else None


@register_generator
class FiniteMagmaPropertiesGenerator(L2SpecGenerator):
    generator_id = "msc08_finite_magma_properties_v1"
    verifier_id = "msc08_finite_magma_properties_verifier_v1"
    msc_codes = ("08A05",)
    msc_primary = "08"
    branch_name = "universal_algebra"
    framing_type = "symbolic"
    structure_family = "msc08_finite_magma_properties_family"
    seed_scope = "msc08_finite_magma_properties_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 3 + difficulty // 2
        valid = bool(rng.getrandbits(1))
        if valid:
            kind = rng.randrange(3)
            if kind == 0:
                permutation = list(range(size))
                rng.shuffle(permutation)
                inverse = [0] * size
                for index, value in enumerate(permutation):
                    inverse[value] = index
                table = [
                    [permutation[(inverse[a] + inverse[b]) % size] for b in range(size)]
                    for a in range(size)
                ]
            elif kind == 1:
                table = [[(a * b) % size for b in range(size)] for a in range(size)]
            else:
                table = [[a for _ in range(size)] for a in range(size)]
        else:
            table = [[rng.randrange(size) for _ in range(size)] for _ in range(size)]
        if not valid and rng.getrandbits(1):
            base = [[(a + b) % size for b in range(size)] for a in range(size)]
            for _ in range(1 + difficulty // 4):
                row = rng.randrange(size)
                column = rng.randrange(size)
                base[row][column] = rng.randrange(size)
            table = base
        associative, identity = _properties(table)
        spec = {
            "spec_version": 1,
            "task_type": "finite_magma_properties",
            "inputs": {"table": table},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["associative", "identity"],
            },
        }
        answer = json.dumps(
            {"associative": associative, "identity": identity},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"finite_magma:n={size}:table={tuple(tuple(row) for row in table)}"
        return spec, answer, (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        table = spec["inputs"]["table"]
        return (
            f"A finite magma on elements 0..{len(table) - 1} has operation table "
            f"T = {table}, where T[a][b] is a*b. Determine whether the operation "
            "is associative and whether a two-sided identity exists. Return a "
            "JSON object with keys associative (true/false) and identity "
            "(the 0-based identity element, or null if none exists)."
        )


@register_generator
class FiniteMagmaPropertiesWordProblemGenerator(FiniteMagmaPropertiesGenerator):
    generator_id = "msc08_finite_magma_properties_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        table = spec["inputs"]["table"]
        return (
            "A finite algebraic structure has the multiplication table "
            f"{table}, with rows and columns indexed from 0. Check whether "
            "multiplication is associative and whether a two-sided identity "
            "exists. Return JSON with keys associative (true/false) and "
            "identity (the 0-based identity, or null)."
        )
