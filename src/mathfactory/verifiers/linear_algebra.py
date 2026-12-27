from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import sympy as sp

from ..models import RawProblem, VerificationLevel, VerificationResult
from ..registry import register_verifier
from ..spec import spec_fingerprint
from ..verification import (
    CandidateParseError,
    candidate_answer_sha256,
    matrices_equivalent,
    matrix_from_json,
    problem_fingerprint,
    steps_fingerprint,
)

_PROBLEM_PATTERN = re.compile(
    r"Solve A x = b over the rationals, where A = (\[\[.*\]\]) "
    r"and b = (\[\[.*\]\])\. Return x as a JSON column matrix\."
)
_DETERMINANT_STEP = re.compile(
    r"det\(A\) = ([+-]?\d+); since it is nonzero, A x = b has a unique solution\."
)
_SOLUTION_STEP = re.compile(r"A\^\(-1\) b = (\[\[.*\]\])")


def _exact_integer_matrix(data: object) -> sp.Matrix:
    if not isinstance(data, list) or not data:
        raise CandidateParseError("matrix must be a non-empty JSON array")
    if len(data) > 8:
        raise CandidateParseError("matrix exceeds the verifier size limit")
    width: int | None = None
    for row in data:
        if not isinstance(row, list) or not row:
            raise CandidateParseError("matrix rows must be non-empty JSON arrays")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise CandidateParseError("matrix rows have inconsistent lengths")
        for item in row:
            if isinstance(item, bool) or not isinstance(item, int):
                raise CandidateParseError("matrix entries must be exact integers")
            if abs(item).bit_length() > 4096:
                raise CandidateParseError("matrix entries exceed the size limit")
    if width is None or width > 8:
        raise CandidateParseError("matrix exceeds the verifier size limit")
    return sp.Matrix(data)


@register_verifier
class LinearSystemVerifier:
    verifier_id = "msc15_linear_system_verifier_v1"
    supported_spec_versions = (1,)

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
            matrix, rhs = self._parse_problem(problem.problem)
            return self._verify_system(
                matrix,
                rhs,
                candidate_answer,
                steps,
                problem_sha256=problem_fingerprint(problem.problem),
                problem_spec_sha256=None,
                checks=checks,
            )
        except (CandidateParseError, ValueError, TypeError, json.JSONDecodeError) as exc:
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

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        checks: list[str] = []
        try:
            spec_hash = spec_fingerprint(spec)
        except Exception:
            spec_hash = None
        try:
            matrix, rhs = self._parse_spec(spec)
            return self._verify_system(
                matrix,
                rhs,
                candidate_answer,
                steps,
                problem_sha256=None,
                problem_spec_sha256=spec_hash,
                checks=checks,
            )
        except (CandidateParseError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_spec_sha256=spec_hash,
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(str(exc),),
            )
        except Exception as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_spec_sha256=spec_hash,
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(f"verifier error: {type(exc).__name__}: {exc}",),
            )

    def _verify_system(
        self,
        matrix: sp.Matrix,
        rhs: sp.Matrix,
        candidate_answer: str,
        steps: Sequence[str] | None,
        *,
        problem_sha256: str | None,
        problem_spec_sha256: str | None,
        checks: list[str],
    ) -> VerificationResult:
        try:
            checks.append("problem_well_posed")
            candidate = matrix_from_json(
                candidate_answer,
                rows=matrix.rows,
                columns=1,
            )
            expected = self._solve(matrix, rhs)
            checks.append("unique_solution_established")
            if not matrices_equivalent(candidate, expected):
                raise CandidateParseError("candidate does not satisfy A x = b")
            checks.append("answer_verified")

            if steps:
                self._verify_steps(steps, matrix, expected)
                checks.append("steps_verified")
                level = VerificationLevel.L3_STEPS_SYMBOLIC
            else:
                level = VerificationLevel.L2_ANSWER_SYMBOLIC
            return VerificationResult(
                passed=True,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_sha256,
                problem_spec_sha256=problem_spec_sha256,
                steps_sha256=steps_fingerprint(steps),
                verification_level=level,
                checks=tuple(checks),
            )
        except (CandidateParseError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_sha256,
                problem_spec_sha256=problem_spec_sha256,
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(str(exc),),
            )
        except Exception as exc:
            return VerificationResult(
                passed=False,
                verifier_id=self.verifier_id,
                candidate_answer_sha256=candidate_answer_sha256(candidate_answer),
                problem_sha256=problem_sha256,
                problem_spec_sha256=problem_spec_sha256,
                steps_sha256=steps_fingerprint(steps),
                checks=tuple(checks),
                errors=(f"verifier error: {type(exc).__name__}: {exc}",),
            )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[sp.Matrix, sp.Matrix]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "solve_linear_system":
            raise CandidateParseError("unexpected task_type for linear-system verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        matrix = _exact_integer_matrix(inputs.get("A"))
        rhs = _exact_integer_matrix(inputs.get("b"))
        if matrix.rows != matrix.cols:
            raise CandidateParseError("coefficient matrix is not square")
        if matrix.rows > 8:
            raise CandidateParseError("coefficient matrix exceeds the verifier size limit")
        if rhs.rows != matrix.rows or rhs.cols != 1:
            raise CandidateParseError("right-hand side has incompatible dimensions")
        if any(not value.is_integer for value in matrix):
            raise CandidateParseError("coefficient matrix must contain exact integers")
        if any(not value.is_integer for value in rhs):
            raise CandidateParseError("right-hand side must contain exact integers")

        answer_schema = spec.get("answer_schema")
        if not isinstance(answer_schema, Mapping):
            raise CandidateParseError("problem_spec answer_schema must be an object")
        if answer_schema.get("kind") != "matrix":
            raise CandidateParseError("linear-system answer_schema must be a matrix")
        if answer_schema.get("rows") != matrix.rows:
            raise CandidateParseError("answer_schema row count does not match A")
        if answer_schema.get("columns") != 1:
            raise CandidateParseError("answer_schema must describe a column vector")
        if answer_schema.get("elements") != "rational":
            raise CandidateParseError("linear-system answers must be rational")
        return matrix, rhs

    @staticmethod
    def _parse_problem(problem_text: str) -> tuple[sp.Matrix, sp.Matrix]:
        match = _PROBLEM_PATTERN.fullmatch(problem_text)
        if match is None:
            raise CandidateParseError("unrecognized linear-system problem format")
        matrix_data = json.loads(match.group(1))
        rhs_data = json.loads(match.group(2))
        matrix = _exact_integer_matrix(matrix_data)
        rhs = _exact_integer_matrix(rhs_data)
        if matrix.rows != matrix.cols:
            raise CandidateParseError("coefficient matrix is not square")
        if matrix.rows > 8:
            raise CandidateParseError("coefficient matrix exceeds the verifier size limit")
        if rhs.rows != matrix.rows or rhs.cols != 1:
            raise CandidateParseError("right-hand side has incompatible dimensions")
        if any(not value.is_integer for value in matrix):
            raise CandidateParseError("coefficient matrix must contain exact integers")
        if any(not value.is_integer for value in rhs):
            raise CandidateParseError("right-hand side must contain exact integers")
        return matrix, rhs

    @staticmethod
    def _solve(matrix: sp.Matrix, rhs: sp.Matrix) -> sp.Matrix:
        if matrix.det() == 0:
            raise CandidateParseError("linear system does not have a unique solution")
        return matrix.LUsolve(rhs)

    @staticmethod
    def _verify_steps(
        steps: Sequence[str],
        matrix: sp.Matrix,
        expected: sp.Matrix,
    ) -> None:
        if len(steps) != 2:
            raise CandidateParseError("expected exactly two verified derivation steps")
        determinant_match = _DETERMINANT_STEP.fullmatch(steps[0])
        if determinant_match is None:
            raise CandidateParseError("malformed determinant step")
        determinant = int(determinant_match.group(1))
        independent_determinant = int(matrix.det())
        if determinant != independent_determinant:
            raise CandidateParseError("incorrect determinant in derivation steps")

        solution_match = _SOLUTION_STEP.fullmatch(steps[1])
        if solution_match is None:
            raise CandidateParseError("malformed solution step")
        stated_solution = matrix_from_json(
            solution_match.group(1),
            rows=expected.rows,
            columns=1,
        )
        if not matrices_equivalent(stated_solution, expected):
            raise CandidateParseError("incorrect solution in derivation steps")
