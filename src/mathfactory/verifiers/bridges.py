from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expression_is_zero,
    expressions_equivalent,
    matrix_from_json,
    parse_json_answer,
)
from .spec_base import SpecVerifierBase
from .wave2_common import parse_bounded_fraction


def _fraction(value: object) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError("boolean is not an exact rational")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is None:
            raise CandidateParseError("invalid rational value")
        return parsed
    raise CandidateParseError("expected an exact rational")


@register_verifier
class LinearOdeSystemVerifier(SpecVerifierBase):
    verifier_id = "msc15_34_linear_ode_system_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        matrix, initial = self._parse_spec(spec)
        candidate = matrix_from_json(candidate_answer, rows=2, columns=1)
        t = sp.Symbol("t")
        if any(not value.free_symbols.issubset({t}) for value in candidate):
            raise CandidateParseError("candidate must only contain the variable t")
        derivative = sp.Matrix([sp.diff(value, t) for value in candidate])
        for residual in derivative - matrix * candidate:
            if not expression_is_zero(residual):
                raise CandidateParseError("candidate does not satisfy the ODE system")
        initial_values = candidate.subs(t, 0)
        if any(value in {sp.nan, sp.zoo} for value in initial_values):
            initial_values = sp.Matrix([sp.limit(value, t, 0) for value in candidate])
        for actual, expected in zip(
            initial_values,
            initial,
            strict=True,
        ):
            if not expressions_equivalent(actual, expected):
                raise CandidateParseError("candidate does not satisfy the initial condition")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("system_residual_zero", "initial_condition_satisfied"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[sp.Matrix, sp.Matrix]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "linear_ode_system":
            raise CandidateParseError("unexpected task_type for ODE system verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_matrix = inputs.get("A")
        raw_initial = inputs.get("x0")
        if (
            not isinstance(raw_matrix, list)
            or len(raw_matrix) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in raw_matrix)
        ):
            raise CandidateParseError("A must be a 2x2 matrix")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for row in raw_matrix
            for value in row
        ):
            raise CandidateParseError("A must contain integers")
        if (
            not isinstance(raw_initial, list)
            or len(raw_initial) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in raw_initial)
        ):
            raise CandidateParseError("x0 must contain two integers")
        return sp.Matrix(raw_matrix), sp.Matrix(raw_initial)


@register_verifier
class RandomWalkStationaryVerifier(SpecVerifierBase):
    verifier_id = "msc05_60_random_walk_stationary_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        n, edges = self._parse_spec(spec)
        adjacency = [[] for _ in range(n)]
        for u, v in edges:
            adjacency[u].append(v)
            adjacency[v].append(u)
        degree = [len(neighbors) for neighbors in adjacency]

        raw_distribution = parse_json_answer(candidate_answer)
        if not isinstance(raw_distribution, list) or len(raw_distribution) != n:
            raise CandidateParseError("candidate must be a list with one entry per vertex")
        distribution = [_fraction(value) for value in raw_distribution]
        if any(value < 0 for value in distribution):
            raise CandidateParseError("stationary probabilities must be non-negative")
        if sum(distribution) != 1:
            raise CandidateParseError("stationary probabilities must sum to 1")

        for target in range(n):
            expected = sum(
                (
                    distribution[source] / degree[source]
                    for source in range(n)
                    if target in adjacency[source]
                ),
                Fraction(0),
            )
            if distribution[target] != expected:
                raise CandidateParseError("candidate is not stationary for the random walk")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("graph_connected", "stationary_equations_satisfied"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[tuple[int, int]]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "random_walk_stationary":
            raise CandidateParseError("unexpected task_type for random walk verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        n = inputs.get("vertices")
        raw_edges = inputs.get("edges")
        if isinstance(n, bool) or not isinstance(n, int) or not 2 <= n <= 20:
            raise CandidateParseError("vertices must be an integer from 2 to 20")
        if not isinstance(raw_edges, list):
            raise CandidateParseError("edges must be a list")
        edges: list[tuple[int, int]] = []
        for raw in raw_edges:
            if (
                not isinstance(raw, list)
                or len(raw) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in raw)
            ):
                raise CandidateParseError("each edge must be [u, v]")
            u, v = raw
            if not 0 <= u < n or not 0 <= v < n or u == v:
                raise CandidateParseError("edge endpoint out of range or self-loop")
            edge = (min(u, v), max(u, v))
            if edge in edges:
                raise CandidateParseError("duplicate edge")
            edges.append(edge)

        adjacency = [[] for _ in range(n)]
        for u, v in edges:
            adjacency[u].append(v)
            adjacency[v].append(u)
        seen = {0}
        queue = deque([0])
        while queue:
            node = queue.popleft()
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        if len(seen) != n:
            raise CandidateParseError("graph must be connected")
        return n, edges


@register_verifier
class QuadraticConstraintVerifier(SpecVerifierBase):
    verifier_id = "msc26_90_quadratic_constraint_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        a, b, c, d, e = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict):
            raise CandidateParseError("candidate must be a JSON object")
        if set(candidate) != {"x", "y", "lambda", "objective"}:
            raise CandidateParseError("candidate must contain x, y, lambda, objective")
        x = _fraction(candidate["x"])
        y = _fraction(candidate["y"])
        multiplier = _fraction(candidate["lambda"])
        objective = _fraction(candidate["objective"])

        if c * x + d * y != e:
            raise CandidateParseError("candidate violates the equality constraint")
        if 2 * (x - a) + multiplier * c != 0:
            raise CandidateParseError("x stationarity condition fails")
        if 2 * (y - b) + multiplier * d != 0:
            raise CandidateParseError("y stationarity condition fails")
        if objective != (x - a) ** 2 + (y - b) ** 2:
            raise CandidateParseError("objective value does not match the candidate point")

        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("constraint_satisfied", "kkt_conditions_satisfied"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "quadratic_equality_optimization":
            raise CandidateParseError("unexpected task_type for constrained verifier")
        if spec.get("convention") != "L = f + lambda*(c*x + d*y - e)":
            raise CandidateParseError("unsupported Lagrangian sign convention")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        values = []
        for key in ("a", "b", "c", "d", "e"):
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise CandidateParseError(f"{key} must be an integer")
            values.append(value)
        if values[2] == 0 and values[3] == 0:
            raise CandidateParseError("constraint coefficients cannot both be zero")
        return values[0], values[1], values[2], values[3], values[4]
