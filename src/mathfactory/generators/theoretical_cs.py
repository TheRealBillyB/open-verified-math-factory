from __future__ import annotations

import itertools
import json
import random
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator


def _circuit_steps(
    variables: int,
    circuits: list[dict[str, Any]],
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


def _evaluate(circuit: dict[str, Any], assignment: tuple[int, ...]) -> int:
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
        elif op == "XOR":
            value = args[0] ^ args[1]
        else:
            raise ValueError(f"unknown gate {op}")
        signals.append(value)
    return signals[circuit["output"]]


def _random_circuit(rng: random.Random, variables: int, gate_count: int) -> dict[str, Any]:
    gates = []
    for index in range(gate_count):
        available = variables + index
        op = rng.choice(["AND", "OR", "XOR", "NOT"])
        if op == "NOT":
            args = [rng.randrange(available)]
        else:
            args = [rng.randrange(available), rng.randrange(available)]
        gates.append({"op": op, "args": args})
    return {"gates": gates, "output": variables + gate_count - 1}


def _copy_circuit(circuit: dict[str, Any]) -> dict[str, Any]:
    return {
        "gates": [dict(gate, args=list(gate["args"])) for gate in circuit["gates"]],
        "output": circuit["output"],
    }


def _equivalent_rewrite(
    rng: random.Random,
    circuit: dict[str, Any],
    variables: int,
) -> dict[str, Any]:
    """Build a genuinely different but equivalent gate graph."""

    result = _copy_circuit(circuit)
    commutative = [
        index
        for index, gate in enumerate(result["gates"])
        if gate["op"] in {"AND", "OR", "XOR"} and gate["args"][0] != gate["args"][1]
    ]
    if commutative:
        index = rng.choice(commutative)
        args = result["gates"][index]["args"]
        result["gates"][index]["args"] = [args[1], args[0]]

    # Rewrite the output gate from its own inputs. Appended gates therefore only
    # reference earlier signals, preserving topological order.
    target = len(result["gates"]) - 1
    gate = result["gates"][target]
    base = variables + len(result["gates"])
    op = gate["op"]
    first = gate["args"][0]
    if op == "AND":
        second = gate["args"][1]
        result["gates"].extend(
            [
                {"op": "NOT", "args": [first]},
                {"op": "NOT", "args": [second]},
                {"op": "OR", "args": [base, base + 1]},
                {"op": "NOT", "args": [base + 2]},
            ]
        )
        new_signal = base + 3
    elif op == "OR":
        second = gate["args"][1]
        result["gates"].extend(
            [
                {"op": "NOT", "args": [first]},
                {"op": "NOT", "args": [second]},
                {"op": "AND", "args": [base, base + 1]},
                {"op": "NOT", "args": [base + 2]},
            ]
        )
        new_signal = base + 3
    elif op == "XOR":
        second = gate["args"][1]
        result["gates"].extend(
            [
                {"op": "OR", "args": [first, second]},
                {"op": "AND", "args": [first, second]},
                {"op": "NOT", "args": [base + 1]},
                {"op": "AND", "args": [base, base + 2]},
            ]
        )
        new_signal = base + 3
    else:
        # NOT a = a XOR (a OR NOT a), where the middle term is constant 1.
        result["gates"].extend(
            [
                {"op": "NOT", "args": [first]},
                {"op": "OR", "args": [first, base]},
                {"op": "XOR", "args": [first, base + 1]},
            ]
        )
        new_signal = base + 2

    result["output"] = new_signal
    return result


@register_generator
class CircuitEquivalenceGenerator(L2SpecGenerator):
    generator_id = "msc68_circuit_equivalence_v1"
    verifier_id = "msc68_circuit_equivalence_verifier_v1"
    msc_codes = ("68Q05",)
    msc_primary = "68"
    branch_name = "mathematical_computer_science"
    framing_type = "symbolic"
    structure_family = "msc68_circuit_equivalence_family"
    seed_scope = "msc68_circuit_equivalence_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        variables = 2 + (difficulty - 1) // 2
        gate_count = 2 + difficulty
        first = _random_circuit(rng, variables, gate_count)
        equivalent = bool(rng.getrandbits(1))
        second = _copy_circuit(first)
        if equivalent:
            second = _equivalent_rewrite(rng, first, variables)
        else:
            if len(second["gates"]) > 1 and rng.getrandbits(1):
                gate_index = rng.randrange(len(second["gates"]))
                gate = second["gates"][gate_index]
                available = variables + gate_index
                argument_index = rng.randrange(len(gate["args"]))
                gate["args"][argument_index] = rng.randrange(available)
            else:
                inverted = variables + len(second["gates"])
                second["gates"].append({"op": "NOT", "args": [first["output"]]})
                second["output"] = inverted
        counterexample = None
        if not equivalent:
            for assignment in itertools.product((0, 1), repeat=variables):
                if _evaluate(first, assignment) != _evaluate(second, assignment):
                    counterexample = list(assignment)
                    break
            if counterexample is None:
                inverted = variables + len(second["gates"])
                second["gates"].append({"op": "NOT", "args": [second["output"]]})
                second["output"] = inverted
                counterexample = [
                    assignment
                    for assignment in itertools.product((0, 1), repeat=variables)
                    if _evaluate(first, assignment) != _evaluate(second, assignment)
                ][0]
        circuits = [first, second]
        spec = {
            "spec_version": 1,
            "task_type": "circuit_equivalence",
            "inputs": {"variables": variables, "circuits": circuits},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["equivalent", "counterexample"],
            },
        }
        answer = json.dumps(
            {"equivalent": equivalent, "counterexample": counterexample},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"circuit_equivalence:variables={variables}"
            f":circuits={json.dumps(circuits, sort_keys=True, separators=(',', ':'))}"
        )
        return spec, answer, _circuit_steps(variables, circuits), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        first, second = values["circuits"]
        return (
            f"Two Boolean circuits use {values['variables']} inputs "
            "x0..x(n-1). Signal indices 0..n-1 are inputs; gate i produces "
            "signal n+i in the listed order. Circuit A = "
            f"{json.dumps(first, sort_keys=True, separators=(',', ':'))}; "
            "circuit B = "
            f"{json.dumps(second, sort_keys=True, separators=(',', ':'))}. "
            "Each gate has an op (AND, OR, XOR, NOT) and args referencing "
            "earlier signals. Determine whether the circuits agree for every "
            "input assignment. Return a JSON object with keys equivalent "
            "(true/false) and counterexample (null if equivalent, otherwise a "
            "length-n bit list [x0, x1, ...] making the outputs differ)."
        )


@register_generator
class CircuitEquivalenceWordProblemGenerator(CircuitEquivalenceGenerator):
    generator_id = "msc68_circuit_equivalence_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        first, second = values["circuits"]
        return (
            "Two digital logic networks must implement the same Boolean "
            f"function of {values['variables']} switches. Inputs are indexed "
            "0..n-1 and gate outputs are appended as n, n+1, ... in order. "
            f"Network A is {json.dumps(first, sort_keys=True, separators=(',', ':'))}; "
            f"network B is {json.dumps(second, sort_keys=True, separators=(',', ':'))}. "
            "Gate ops are AND, OR, XOR, and NOT, with args referencing earlier "
            "signals. Check equivalence on all input assignments. Return JSON "
            "with keys equivalent (true/false) and counterexample (null when "
            "equivalent, otherwise a length-n bit list [x0, x1, ...] making the "
            "outputs differ)."
        )
