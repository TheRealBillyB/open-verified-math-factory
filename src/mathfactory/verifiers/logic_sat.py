from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import z3

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


@register_verifier
class LogicSatVerifier(SpecVerifierBase):
    verifier_id = "msc03_logic_sat_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        n, clauses = self._parse_spec(spec)
        variables = [z3.Bool(f"x{index}") for index in range(n)]
        constraints = []
        for clause in clauses:
            literals = []
            for index, polarity in clause:
                literal = variables[index]
                literals.append(literal if polarity else z3.Not(literal))
            constraints.append(z3.Or(*literals))

        solver = z3.Solver()
        solver.set(timeout=5000)
        solver.add(*constraints)
        if solver.check() != z3.sat:
            raise CandidateParseError("the generated formula is not satisfiable")

        assignment = parse_json_answer(candidate_answer)
        if not isinstance(assignment, dict):
            raise CandidateParseError("candidate must be a JSON object")
        expected_keys = {f"x{index}" for index in range(n)}
        if set(assignment) != expected_keys:
            raise CandidateParseError("candidate must assign every variable exactly once")
        for key, value in assignment.items():
            if not isinstance(value, bool):
                raise CandidateParseError(f"assignment for {key} must be boolean")

        assignment_constraints = [
            variables[index] if assignment[f"x{index}"] else z3.Not(variables[index])
            for index in range(n)
        ]
        check = z3.Solver()
        check.set(timeout=5000)
        check.add(*constraints)
        check.add(*assignment_constraints)
        if check.check() != z3.sat:
            raise CandidateParseError("candidate assignment does not satisfy the formula")

        assignment_values = [assignment[f"x{index}"] for index in range(n)]
        literal_values = [
            [assignment[f"x{variable}"] == polarity for variable, polarity in clause]
            for clause in clauses
        ]
        expected_steps = (
            step_text("witness", assignment=assignment_values),
            step_text("literal_values", clauses=literal_values),
            step_text(
                "satisfied_clauses",
                count=sum(1 for values in literal_values if any(values)),
            ),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=("formula_satisfiable", "candidate_satisfies_formula", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, list[list[tuple[int, bool]]]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "sat_model":
            raise CandidateParseError("unexpected task_type for SAT verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        n = inputs.get("variables")
        raw_clauses = inputs.get("clauses")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10:
            raise CandidateParseError("variables must be an integer from 1 to 10")
        if not isinstance(raw_clauses, list) or not raw_clauses:
            raise CandidateParseError("clauses must be a non-empty list")

        clauses: list[list[tuple[int, bool]]] = []
        for raw_clause in raw_clauses:
            if not isinstance(raw_clause, list) or not raw_clause:
                raise CandidateParseError("each clause must be a non-empty list")
            clause: list[tuple[int, bool]] = []
            for literal in raw_clause:
                if (
                    not isinstance(literal, list)
                    or len(literal) != 2
                    or isinstance(literal[0], bool)
                    or not isinstance(literal[0], int)
                    or not isinstance(literal[1], bool)
                ):
                    raise CandidateParseError("literal must be [variable_index, polarity]")
                index, polarity = literal
                if not 0 <= index < n:
                    raise CandidateParseError("literal variable index out of range")
                clause.append((index, polarity))
            clauses.append(clause)
        return n, clauses
