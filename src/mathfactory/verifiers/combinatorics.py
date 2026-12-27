from __future__ import annotations

import math
import re
from collections.abc import Sequence

from ..models import RawProblem, VerificationLevel, VerificationResult
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    candidate_answer_sha256,
    parse_exact_int,
    problem_fingerprint,
    steps_fingerprint,
)

_PROBLEM_PATTERN = re.compile(
    r"How many (\d+)-element subsets can be chosen from a set with (\d+) elements\? "
    r"Return an exact integer\."
)
_FORMULA_STEP = "The number of k-element subsets of an n-element set is C(n, k) = n!/(k!(n-k)!)."
_EVALUATION_STEP = re.compile(r"C\((\d+), (\d+)\) = (\d+)!/\((\d+)!\((\d+)-(\d+)\)!\) = ([+-]?\d+)")


@register_verifier
class CombinationsVerifier:
    verifier_id = "msc05_combinations_verifier_v1"

    def verify(
        self,
        problem: RawProblem,
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        checks: list[str] = []
        try:
            n, k = self._parse_problem(problem.problem)
            if not 0 <= k <= n:
                raise CandidateParseError("subset size is outside the valid domain")
            if n > 1000:
                raise CandidateParseError("problem size exceeds the verifier limit")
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
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
                verification_level=level,
                checks=tuple(checks),
            )
        except (CandidateParseError, ValueError) as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(str(exc),),
            )
        except Exception as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_fingerprint(problem.problem),
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(f"verifier error: {type(exc).__name__}: {exc}",),
            )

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
