from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ..models import RawProblem, VerificationLevel, VerificationResult
from ..registry import register_verifier
from ..spec import spec_fingerprint
from ..verification import (
    CandidateParseError,
    candidate_answer_sha256,
    parse_exact_int,
    problem_fingerprint,
    steps_fingerprint,
)
from .spec_base import SpecVerifierBase

_PROBLEM_PATTERN = re.compile(
    r"How many (\d+)-element subsets can be chosen from a set with (\d+) elements\? "
    r"Return an exact integer\."
)
_FORMULA_STEP = "The number of k-element subsets of an n-element set is C(n, k) = n!/(k!(n-k)!)."
_EVALUATION_STEP = re.compile(r"C\((\d+), (\d+)\) = (\d+)!/\((\d+)!\((\d+)-(\d+)\)!\) = ([+-]?\d+)")


@register_verifier
class CombinationsVerifier(SpecVerifierBase):
    verifier_id = "msc05_combinations_verifier_v1"

    def verify(
        self,
        problem: RawProblem,
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        if problem.problem_spec is not None:
            result = self.verify_spec(problem.problem_spec, candidate_answer, steps)
            return replace(
                result,
                problem_sha256=problem_fingerprint(problem.problem),
                problem_spec_sha256=spec_fingerprint(problem.problem_spec),
            )

        checks: list[str] = []
        try:
            n, k = self._parse_problem(problem.problem)
            if not 0 <= k <= n:
                raise CandidateParseError("subset size is outside the valid domain")
            checks.append("problem_well_posed")
            expected = math.comb(n, k)
            candidate = parse_exact_int(candidate_answer)
            if candidate != expected:
                raise CandidateParseError("candidate does not equal C(n, k)")
            checks.append("answer_verified")

            if steps:
                self._verify_steps(steps, n, k, expected)
                checks.append("steps_verified")
                level = VerificationLevel.L3_STEPS_SYMBOLIC
            else:
                level = VerificationLevel.L2_ANSWER_SYMBOLIC
            return VerificationResult(
                passed=True,
                verifier_id=self.verifier_id,
                verification_level=level,
                checks=tuple(checks),
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
            )
        except (CandidateParseError, ValueError) as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                checks=tuple(checks),
                errors=(str(exc),),
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
            )
        except Exception as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                checks=tuple(checks),
                errors=(f"verifier error: {type(exc).__name__}: {exc}",),
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
            )

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        checks: list[str] = []
        try:
            n, k = self._parse_spec(spec)
            checks.append("problem_well_posed")
            expected = math.comb(n, k)
            candidate = parse_exact_int(candidate_answer)
            if candidate != expected:
                raise CandidateParseError("candidate does not equal C(n, k)")
            checks.append("answer_verified")

            if steps:
                self._verify_steps(steps, n, k, expected)
                checks.append("steps_verified")
                level = VerificationLevel.L3_STEPS_SYMBOLIC
            else:
                level = VerificationLevel.L2_ANSWER_SYMBOLIC
            return self._result(
                passed=True,
                candidate_answer=candidate_answer,
                steps=steps,
                verification_level=level,
                checks=checks,
            )
        except (CandidateParseError, ValueError, TypeError) as exc:
            return self._result(
                passed=False,
                candidate_answer=candidate_answer,
                steps=steps,
                checks=checks,
                errors=(str(exc),),
            )
        except Exception as exc:
            return self._result(
                passed=False,
                candidate_answer=candidate_answer,
                steps=steps,
                checks=checks,
                errors=(f"verifier error: {type(exc).__name__}: {exc}",),
            )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "combinations_count":
            raise CandidateParseError("unexpected task_type for combinations verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        n = inputs.get("n")
        k = inputs.get("k")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise CandidateParseError("n must be a non-negative integer")
        if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= n:
            raise CandidateParseError("k must be an integer between 0 and n")
        return n, k

    @staticmethod
    def _parse_problem(problem_text: str) -> tuple[int, int]:
        match = _PROBLEM_PATTERN.fullmatch(problem_text)
        if match is None:
            raise CandidateParseError("unrecognized combinations problem format")
        return int(match.group(2)), int(match.group(1))

    @staticmethod
    def _verify_steps(
        steps: Sequence[str],
        n: int,
        k: int,
        expected: int,
    ) -> None:
        if len(steps) != 2 or steps[0] != _FORMULA_STEP:
            raise CandidateParseError("missing or malformed combinations formula step")
        match = _EVALUATION_STEP.fullmatch(steps[1])
        if match is None:
            raise CandidateParseError("malformed combinations evaluation step")
        step_n, step_k, factorial_n, factorial_k, subtraction_n, subtraction_k, step_answer = (
            int(value) for value in match.groups()
        )
        if (step_n, step_k) != (n, k):
            raise CandidateParseError("derivation step changes the problem parameters")
        if (factorial_n, factorial_k, subtraction_n, subtraction_k) != (n, k, n, k):
            raise CandidateParseError("factorial step does not match the problem")
        if step_answer != expected:
            raise CandidateParseError("incorrect binomial coefficient in derivation steps")
