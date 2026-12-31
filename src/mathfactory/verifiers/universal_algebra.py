from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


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


@register_verifier
class FiniteMagmaPropertiesVerifier(SpecVerifierBase):
    verifier_id = "msc08_finite_magma_properties_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        table = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "associative",
            "identity",
        }:
            raise CandidateParseError("candidate must contain associative and identity")
        if not isinstance(candidate["associative"], bool):
            raise CandidateParseError("associative must be boolean")
        identity = candidate["identity"]
        if identity is not None and (isinstance(identity, bool) or not isinstance(identity, int)):
            raise CandidateParseError("identity must be an integer or null")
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
        expected_identity = identities[0] if len(identities) == 1 else None
        if candidate["associative"] != associative:
            raise CandidateParseError("incorrect associativity classification")
        if identity != expected_identity:
            raise CandidateParseError("incorrect identity element")
        derived_associative, counterexample, triples_checked = _associativity_details(table)
        derived_identity, identity_witnesses = _identity_witnesses(table)
        if (derived_associative, derived_identity) != (associative, expected_identity):
            raise CandidateParseError("magma derivation is inconsistent with the answer")
        expected_steps = [
            step_text(
                "associativity_check",
                associative=associative,
                counterexample=counterexample,
                triples_checked=triples_checked,
            ),
            step_text(
                "identity_check",
                identity=expected_identity,
                witnesses=identity_witnesses,
            ),
        ]
        if expected_identity is not None:
            expected_steps.append(
                step_text(
                    "inverse_check",
                    identity=expected_identity,
                    witnesses=_inverse_witnesses(table, expected_identity),
                )
            )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("associativity_enumerated", "identity_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "finite_magma_properties":
            raise CandidateParseError("unexpected task_type for magma verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        table = inputs.get("table")
        if not isinstance(table, list) or not 2 <= len(table) <= 9:
            raise CandidateParseError("table must have size 2..9")
        size = len(table)
        if any(not isinstance(row, list) or len(row) != size for row in table):
            raise CandidateParseError("operation table must be square")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < size
            for row in table
            for value in row
        ):
            raise CandidateParseError("table entries must be elements")
        return [list(row) for row in table]
