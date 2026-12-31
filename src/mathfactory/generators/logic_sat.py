from __future__ import annotations

import json
import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


@register_generator
class LogicSatGenerator:
    generator_id = "msc03_logic_sat_v1"
    verifier_id = "msc03_logic_sat_verifier_v1"
    msc_codes = ("03B05",)
    msc_primary = "03"
    branch_name = "logic_sat"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc03_logic_sat_family"
    seed_scope = "msc03_logic_sat_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        variable_count = min(2 + difficulty // 2, 6)
        clause_count = variable_count + difficulty
        planted = {f"x{index}": bool(rng.getrandbits(1)) for index in range(variable_count)}
        clauses: list[list[list[int | bool]]] = []
        seen_clauses: set[tuple[tuple[int, bool], ...]] = set()
        while len(clauses) < clause_count:
            variables = rng.sample(range(variable_count), k=min(3, variable_count))
            clause: list[list[int | bool]] = []
            for variable in variables:
                clause.append([variable, bool(rng.getrandbits(1))])
            if not any(planted[f"x{variable}"] == polarity for variable, polarity in clause):
                clause[0][1] = not clause[0][1]
            clause_key = tuple(sorted((variable, polarity) for variable, polarity in clause))
            if clause_key in seen_clauses:
                continue
            seen_clauses.add(clause_key)
            clauses.append(clause)
        spec = {
            "spec_version": 1,
            "task_type": "sat_model",
            "inputs": {
                "variables": variable_count,
                "clauses": clauses,
            },
            "answer_schema": {
                "kind": "json_object",
                "keys": [f"x{index}" for index in range(variable_count)],
                "values": "bool",
            },
        }
        answer = json.dumps(planted, sort_keys=True, separators=(",", ":"))
        structure_key = (
            f"logic_sat:n={variable_count}:clauses={json.dumps(clauses, separators=(',', ':'))}"
        )
        assignment = [planted[f"x{index}"] for index in range(variable_count)]
        literal_values = [
            [planted[f"x{variable}"] == polarity for variable, polarity in clause]
            for clause in clauses
        ]
        steps = (
            step_text("witness", assignment=assignment),
            step_text("literal_values", clauses=literal_values),
            step_text(
                "satisfied_clauses",
                count=sum(1 for values in literal_values if any(values)),
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        clauses = spec["inputs"]["clauses"]
        rendered = []
        for clause in clauses:
            literals = []
            for variable, polarity in clause:
                name = f"x{variable}"
                literals.append(name if polarity else f"¬{name}")
            rendered.append("(" + " ∨ ".join(literals) + ")")
        return (
            "Find a satisfying assignment for the CNF formula "
            + " ∧ ".join(rendered)
            + ". Return a JSON object mapping each variable to true or false."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class LogicSatWordProblemGenerator(LogicSatGenerator):
    generator_id = "msc03_logic_sat_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        clauses = spec["inputs"]["clauses"]
        constraints = []
        for clause in clauses:
            parts = []
            for variable, polarity in clause:
                parts.append(f"switch x{variable} is " + ("ON" if polarity else "OFF"))
            constraints.append("(" + " OR ".join(parts) + ")")
        return (
            "A control panel has switches x0 through "
            f"x{int(spec['inputs']['variables']) - 1}. Find an ON/OFF assignment "
            "satisfying all constraints: "
            + " AND ".join(constraints)
            + ". Return a JSON object mapping each variable to true or false."
        )
