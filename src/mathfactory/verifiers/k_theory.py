from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import combinations
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text


@register_verifier
class FreeResolutionK0Verifier(L3SpecVerifierBase):
    verifier_id = "msc19_free_resolution_k0_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "free_resolution_k0":
            raise CandidateParseError("unexpected task_type for K-theory verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        matrix = inputs.get("matrix")
        if (
            not isinstance(matrix, list)
            or not 1 <= len(matrix) <= 7
            or any(not isinstance(row, list) for row in matrix)
        ):
            raise CandidateParseError("matrix must be a non-empty integer matrix")
        columns = len(matrix[0])
        rows = len(matrix)
        if (
            not columns < rows <= 8
            or any(len(row) != columns for row in matrix)
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for row in matrix
                for value in row
            )
        ):
            raise CandidateParseError("invalid free-resolution presentation")
        sympy_matrix = sp.Matrix(matrix)
        if sympy_matrix.rank() != columns:
            raise CandidateParseError("presentation matrix must have full column rank")
        determinant = 0
        for minor_rows in combinations(range(rows), columns):
            minor = sympy_matrix.extract(minor_rows, range(columns)).det()
            determinant = math.gcd(determinant, abs(int(minor)))
        answer = {
            "k0_class": rows - columns,
            "rank": columns,
            "determinantal_divisor": determinant,
        }
        steps = (
            step_text("k0_euler_class", value=rows - columns),
            step_text("presentation_rank", value=columns),
            step_text("maximal_minor_gcd", value=determinant),
        )
        return answer, steps
