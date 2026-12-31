"""Core data contracts for deterministic dataset generation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

SCHEMA_VERSION = "2.1.0"


class VerificationLevel(StrEnum):
    L1_ANSWER_NUMERIC = "L1_ANSWER_NUMERIC"
    L2_ANSWER_SYMBOLIC = "L2_ANSWER_SYMBOLIC"
    L3_STEPS_SYMBOLIC = "L3_STEPS_SYMBOLIC"
    L4_FORMAL_PROOF = "L4_FORMAL_PROOF"


class Tier(StrEnum):
    TIER1_SYMBOLIC = "tier1_symbolic"
    TIER2_ENRICHED = "tier2_enriched"


@dataclass(frozen=True, slots=True)
class RawProblem:
    """A generated problem before independent verification."""

    problem: str
    final_answer: str
    answer_format: str
    msc_codes: tuple[str, ...]
    msc_primary: str
    branch_name: str
    difficulty: int
    framing_type: str = "symbolic"
    solution_steps: tuple[str, ...] = ()
    structure_key: str = ""
    structure_family: str | None = None
    problem_spec: Mapping[str, Any] | None = None
    spec_hash: str | None = None

    def __post_init__(self) -> None:
        if not self.problem.strip():
            raise ValueError("problem must not be empty")
        if not 1 <= self.difficulty <= 10:
            raise ValueError("difficulty must be between 1 and 10")
        if not self.msc_codes:
            raise ValueError("at least one MSC code is required")
        if self.problem_spec is not None:
            from .spec import canonical_spec_json, spec_fingerprint

            canonical_spec_json(self.problem_spec)
            computed_hash = spec_fingerprint(self.problem_spec)
            if self.spec_hash is not None and self.spec_hash != computed_hash:
                raise ValueError("spec_hash does not match problem_spec")
            object.__setattr__(self, "spec_hash", computed_hash)
        elif self.spec_hash is not None:
            raise ValueError("spec_hash requires problem_spec")
        if not self.structure_key:
            fallback = self.spec_hash if self.spec_hash is not None else self.problem
            object.__setattr__(self, "structure_key", fallback)


@dataclass(frozen=True, slots=True)
class GeneratedProblem:
    """A raw problem together with its deterministic provenance."""

    problem: RawProblem
    generator_id: str
    verifier_id: str
    seed: int
    structure_hash: str


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """The result of an independent verifier invocation."""

    passed: bool
    verifier_id: str
    verification_level: VerificationLevel | None = None
    checks: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)
    candidate_answer_sha256: str | None = None
    problem_sha256: str | None = None
    steps_sha256: str | None = None
    problem_spec_sha256: str | None = None

    def __bool__(self) -> bool:
        return self.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "verifier_id": self.verifier_id,
            "verification_level": (
                self.verification_level.value if self.verification_level is not None else None
            ),
            "checks": list(self.checks),
            "errors": list(self.errors),
            "details": dict(self.details),
            "candidate_answer_sha256": self.candidate_answer_sha256,
            "problem_sha256": self.problem_sha256,
            "steps_sha256": self.steps_sha256,
            "problem_spec_sha256": self.problem_spec_sha256,
        }


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    """A row matching the public Parquet schema."""

    id: str
    split: str
    tier: str
    msc_primary: str
    msc_codes: tuple[str, ...]
    branch_name: str
    is_cross_branch: bool
    difficulty: int
    framing_type: str
    problem: str
    problem_spec: str | None
    spec_hash: str | None
    solution_steps: tuple[str, ...]
    final_answer: str
    answer_format: str
    verification_level: str
    verifier_id: str
    generator_id: str
    seed: int
    structure_hash: str
    provenance: str
    has_diagram: bool = False
    diagram_svg: str | None = None
    diagram_png: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "split": self.split,
            "tier": self.tier,
            "msc_primary": self.msc_primary,
            "msc_codes": list(self.msc_codes),
            "branch_name": self.branch_name,
            "is_cross_branch": self.is_cross_branch,
            "difficulty": self.difficulty,
            "framing_type": self.framing_type,
            "problem": self.problem,
            "problem_spec": self.problem_spec,
            "spec_hash": self.spec_hash,
            "solution_steps": list(self.solution_steps),
            "final_answer": self.final_answer,
            "answer_format": self.answer_format,
            "verification_level": self.verification_level,
            "verifier_id": self.verifier_id,
            "generator_id": self.generator_id,
            "seed": self.seed,
            "structure_hash": self.structure_hash,
            "provenance": self.provenance,
            "has_diagram": self.has_diagram,
            "diagram_svg": self.diagram_svg,
            "diagram_png": (dict(self.diagram_png) if self.diagram_png is not None else None),
        }
