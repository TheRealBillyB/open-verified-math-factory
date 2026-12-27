"""Shared helpers for spec-first independent verifiers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ..models import VerificationLevel, VerificationResult
from ..spec import spec_fingerprint
from ..verification import (
    CandidateParseError,
    candidate_answer_sha256,
    problem_fingerprint,
    steps_fingerprint,
)


class SpecVerifierBase:
    """Base class that binds a spec-level verifier to the row contract."""

    verifier_id: str = ""
    supported_spec_versions: tuple[int, ...] = (1,)

    def verify(
        self,
        problem,
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        if problem.problem_spec is None:
            return self._failure(
                candidate_answer,
                steps,
                errors=("problem_spec is required for this verifier",),
                problem_spec_sha256=None,
            )
        try:
            result = self.verify_spec(problem.problem_spec, candidate_answer, steps)
        except Exception as exc:
            return self._failure(
                candidate_answer,
                steps,
                errors=(f"verifier error: {type(exc).__name__}: {exc}",),
                problem_spec_sha256=spec_fingerprint(problem.problem_spec),
            )
        return replace(
            result,
            verifier_id=self.verifier_id,
            candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
            problem_sha256=problem_fingerprint(problem.problem),
            steps_sha256=steps_fingerprint(steps),
            problem_spec_sha256=spec_fingerprint(problem.problem_spec),
        )

    def verify_spec(
        self,
        spec,
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        raise NotImplementedError

    def _result(
        self,
        *,
        passed: bool,
        candidate_answer: str,
        steps: Sequence[str] | None,
        verification_level: VerificationLevel | None = None,
        checks: Sequence[str] = (),
        errors: Sequence[str] = (),
    ) -> VerificationResult:
        return VerificationResult(
            passed=passed,
            verifier_id=self.verifier_id,
            verification_level=verification_level,
            checks=tuple(checks),
            errors=tuple(errors),
            candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
            steps_sha256=steps_fingerprint(steps),
        )

    def _failure(
        self,
        candidate_answer: str,
        steps: Sequence[str] | None,
        *,
        errors: Sequence[str],
        problem_spec_sha256: str | None = None,
        checks: Sequence[str] = (),
    ) -> VerificationResult:
        return VerificationResult(
            passed=False,
            verifier_id=self.verifier_id,
            candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
            steps_sha256=steps_fingerprint(steps),
            problem_spec_sha256=problem_spec_sha256,
            checks=tuple(checks),
            errors=tuple(errors),
        )

    @staticmethod
    def require_no_steps(steps: Sequence[str] | None) -> None:
        if steps:
            raise CandidateParseError("step verification is not supported for this family")
