from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import z3

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _circuit_steps(
    variables: int,
    circuits: list[Mapping[str, Any]],
) -> tuple[str, ...]:
    first, second = circuits
    rows = []
    counterexample = None
    for assignment in itertools.product((0, 1), repeat=variables):
        first_value = _evaluate(first, assignment)
        second_value = _evaluate(second, assignment)
        rows.append(f"{''.join(str(bit) for bit in assignment)}:{first_value}:{second_value}")
        if counterexample is None and first_value != second_value:
            counterexample = list(assignment)
    return (
        step_text("truth_table", variables=variables, rows=rows),
        step_text(
            "equivalence_result",
            equivalent=counterexample is None,
            counterexample=counterexample,
        ),
    )


def _evaluate(circuit: Mapping[str, Any], assignment: Sequence[int]) -> int:
    signals = list(assignment)
    for gate in circuit["gates"]:
        op = gate["op"]
        args = [signals[index] for index in gate["args"]]
        if op == "NOT":
            value = 1 - args[0]
        elif op == "AND":
            value = int(args[0] and args[1])
        elif op == "OR":
            value = int(args[0] or args[1])
        else:
            value = args[0] ^ args[1]
        signals.append(value)
    return signals[circuit["output"]]


def _z3_expression(circuit: Mapping[str, Any], variables: Sequence[z3.BoolRef]):
    signals = list(variables)
    for gate in circuit["gates"]:
        op = gate["op"]
        args = [signals[index] for index in gate["args"]]
        if op == "NOT":
            value = z3.Not(args[0])
        elif op == "AND":
            value = z3.And(args[0], args[1])
        elif op == "OR":
            value = z3.Or(args[0], args[1])
        else:
            value = z3.Xor(args[0], args[1])
        signals.append(value)
    return signals[circuit["output"]]


@register_verifier
class CircuitEquivalenceVerifier(SpecVerifierBase):
    verifier_id = "msc68_circuit_equivalence_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        variables, circuits = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "equivalent",
            "counterexample",
        }:
            raise CandidateParseError("candidate must contain equivalent and counterexample")
        if not isinstance(candidate["equivalent"], bool):
            raise CandidateParseError("equivalent must be boolean")
        counterexample = candidate["counterexample"]
        if candidate["equivalent"]:
            if counterexample is not None:
                raise CandidateParseError("equivalent circuits must have null counterexample")
        else:
            if (
                not isinstance(counterexample, list)
                or len(counterexample) != variables
                or any(isinstance(bit, bool) or bit not in (0, 1) for bit in counterexample)
            ):
                raise CandidateParseError("counterexample must be a length-n bit list")
            if _evaluate(circuits[0], counterexample) == _evaluate(circuits[1], counterexample):
                raise CandidateParseError("supplied assignment is not a counterexample")

        symbols = [z3.Bool(f"x{index}") for index in range(variables)]
        solver = z3.Solver()
        solver.set(timeout=10_000)
        solver.add(_z3_expression(circuits[0], symbols) != _z3_expression(circuits[1], symbols))
        result = solver.check()
        if result == z3.unknown:
            raise CandidateParseError("Z3 could not decide circuit equivalence")
        z3_equivalent = result == z3.unsat
        if candidate["equivalent"] != z3_equivalent:
            raise CandidateParseError("candidate equivalence does not match Z3")
        level, step_checks = verify_optional_steps(steps, _circuit_steps(variables, circuits))
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("z3_equivalence_checked", "counterexample_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[int, list[Mapping[str, Any]]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "circuit_equivalence":
            raise CandidateParseError("unexpected task_type for circuit verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        variables = inputs.get("variables")
        raw_circuits = inputs.get("circuits")
        if (
            isinstance(variables, bool)
            or not isinstance(variables, int)
            or not 1 <= variables <= 10
        ):
            raise CandidateParseError("variables must be from 1 to 10")
        if not isinstance(raw_circuits, list) or len(raw_circuits) != 2:
            raise CandidateParseError("circuits must contain two circuits")
        circuits = []
        for raw in raw_circuits:
            if not isinstance(raw, Mapping):
                raise CandidateParseError("circuit must be an object")
            gates = raw.get("gates")
            output = raw.get("output")
            if not isinstance(gates, list) or not 1 <= len(gates) <= 30:
                raise CandidateParseError("gates must be a list of length 1..30")
            for index, gate in enumerate(gates):
                if not isinstance(gate, Mapping) or set(gate) != {"op", "args"}:
                    raise CandidateParseError("gate must contain op and args")
                op = gate["op"]
                args = gate["args"]
                if op not in {"AND", "OR", "XOR", "NOT"}:
                    raise CandidateParseError("unsupported gate op")
                arity = 1 if op == "NOT" else 2
                if (
                    not isinstance(args, list)
                    or len(args) != arity
                    or any(
                        isinstance(arg, bool)
                        or not isinstance(arg, int)
                        or not 0 <= arg < variables + index
                        for arg in args
                    )
                ):
                    raise CandidateParseError("gate args must reference earlier signals")
            if (
                isinstance(output, bool)
                or not isinstance(output, int)
                or not 0 <= output < variables + len(gates)
            ):
                raise CandidateParseError("invalid circuit output")
            circuits.append({"gates": gates, "output": output})
        return variables, circuits
