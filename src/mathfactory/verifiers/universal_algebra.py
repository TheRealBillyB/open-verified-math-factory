from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase


@register_verifier
class FiniteMagmaPropertiesVerifier(SpecVerifierBase):
    verifier_id = "msc08_finite_magma_properties_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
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
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("associativity_enumerated", "identity_verified"),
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
