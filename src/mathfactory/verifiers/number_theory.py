from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import gcd, prod
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_exact_int
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


@register_verifier
class CrtVerifier(SpecVerifierBase):
    verifier_id = "msc11_crt_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        moduli, residues, modulus = self._parse_spec(spec)
        candidate = parse_exact_int(candidate_answer)
        if not 0 <= candidate < modulus:
            raise CandidateParseError("candidate is outside the canonical residue range")
        for divisor, residue in zip(moduli, residues, strict=True):
            if candidate % divisor != residue:
                raise CandidateParseError(f"candidate fails the congruence modulo {divisor}")
        partial_products: list[int] = []
        inverses: list[int] = []
        contributions: list[int] = []
        for residue, factor in zip(residues, moduli, strict=True):
            partial = modulus // factor
            inverse = pow(partial, -1, factor)
            partial_products.append(partial)
            inverses.append(inverse)
            contributions.append(residue * partial * inverse)
        reconstructed = sum(contributions) % modulus
        if candidate != reconstructed:
            raise CandidateParseError("candidate does not match CRT reconstruction")
        expected_steps = (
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
                value=reconstructed,
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("moduli_valid", "all_congruences_satisfied", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[int], list[int], int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "chinese_remainder":
            raise CandidateParseError("unexpected task_type for CRT verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        moduli = inputs.get("moduli")
        residues = inputs.get("residues")
        if not isinstance(moduli, list) or not isinstance(residues, list):
            raise CandidateParseError("moduli and residues must be lists")
        if len(moduli) < 2 or len(moduli) != len(residues):
            raise CandidateParseError("moduli and residues must have equal length >= 2")
        for modulus in moduli:
            if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus < 2:
                raise CandidateParseError("moduli must be integers greater than 1")
        for index, modulus in enumerate(moduli):
            for other in moduli[index + 1 :]:
                if gcd(modulus, other) != 1:
                    raise CandidateParseError("moduli must be pairwise coprime")
        for residue, modulus in zip(residues, moduli, strict=True):
            if (
                isinstance(residue, bool)
                or not isinstance(residue, int)
                or not 0 <= residue < modulus
            ):
                raise CandidateParseError("residue must satisfy 0 <= residue < modulus")
        return list(moduli), list(residues), prod(moduli)
