from __future__ import annotations

import json
import random
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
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


def _associativity_details(
    table: list[list[int]],
) -> tuple[bool, dict[str, int] | None, int]:
    size = len(table)
    triples_checked = 0
    for a in range(size):
        for b in range(size):
            for c in range(size):
                triples_checked += 1
                left = table[table[a][b]][c]
                right = table[a][table[b][c]]
                if left != right:
                    return (
                        False,
                        {"a": a, "b": b, "c": c, "left": left, "right": right},
                        triples_checked,
                    )
    return True, None, triples_checked


def _identity_witnesses(table: list[list[int]]) -> tuple[int | None, list[dict[str, object]]]:
    size = len(table)
    witnesses: list[dict[str, object]] = []
    identities: list[int] = []
    for element in range(size):
        left_identity = all(table[element][value] == value for value in range(size))
        right_identity = all(table[value][element] == value for value in range(size))
        witnesses.append(
            {
                "element": element,
                "left_identity": left_identity,
                "right_identity": right_identity,
            }
        )
        if left_identity and right_identity:
            identities.append(element)
    identity = identities[0] if len(identities) == 1 else None
    return identity, witnesses


def _inverse_witnesses(table: list[list[int]], identity: int) -> list[dict[str, object]]:
    witnesses: list[dict[str, object]] = []
    for element in range(len(table)):
        candidates = [
            other
            for other in range(len(table))
            if table[element][other] == identity and table[other][element] == identity
        ]
        witnesses.append(
            {
                "element": element,
                "inverse": candidates[0] if candidates else None,
                "candidates": candidates,
            }
        )
    return witnesses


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
        derived_associative, counterexample, triples_checked = _associativity_details(table)
        derived_identity, identity_witnesses = _identity_witnesses(table)
        if (derived_associative, derived_identity) != (associative, identity):
            raise ValueError("magma derivation does not match the computed answer")
        steps = [
            step_text(
                "associativity_check",
                associative=associative,
                counterexample=counterexample,
                triples_checked=triples_checked,
            ),
            step_text(
                "identity_check",
                identity=identity,
                witnesses=identity_witnesses,
            ),
        ]
        if identity is not None:
            steps.append(
                step_text(
                    "inverse_check",
                    identity=identity,
                    witnesses=_inverse_witnesses(table, identity),
                )
            )
        structure_key = f"finite_magma:n={size}:table={tuple(tuple(row) for row in table)}"
        return spec, answer, tuple(steps), structure_key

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
