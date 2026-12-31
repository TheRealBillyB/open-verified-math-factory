from __future__ import annotations

import json
import re

import pytest

FAMILY_IDS = (
    "msc03_automata_language_v1",
    "msc03_automata_language_word_v1",
    "msc06_heyting_lattice_v1",
    "msc06_heyting_lattice_word_v1",
    "msc18_finite_category_v1",
    "msc18_finite_category_word_v1",
)


def _load_registry():
    import mathfactory.generators.logic_categories_depth5  # noqa: F401
    import mathfactory.verifiers.logic_categories_depth5  # noqa: F401
    from mathfactory.registry import create_generator, create_verifier

    return create_generator, create_verifier


@pytest.mark.parametrize("generator_id", FAMILY_IDS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth5_l3_contract_and_steps(generator_id: str, difficulty: int) -> None:
    from mathfactory.models import VerificationLevel
    from mathfactory.seeding import derive_seed, rng_for

    create_generator, create_verifier = _load_registry()
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed = derive_seed(2030, generator.seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)
    assert problem.problem_spec is not None
    assert generator._render(problem.problem_spec) == problem.problem
    for step in problem.solution_steps:
        parsed = json.loads(step)
        assert isinstance(parsed, dict) and "step" in parsed
    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    assert "steps_verified" in result.checks
    assert verifier.verify(problem, problem.final_answer).passed
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted"}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize(
    ("symbolic_id", "word_id"),
    (
        ("msc03_automata_language_v1", "msc03_automata_language_word_v1"),
        ("msc06_heyting_lattice_v1", "msc06_heyting_lattice_word_v1"),
        ("msc18_finite_category_v1", "msc18_finite_category_word_v1"),
    ),
)
def test_depth5_framing_parity(symbolic_id: str, word_id: str) -> None:
    from mathfactory.seeding import derive_seed, rng_for

    create_generator, _ = _load_registry()
    symbolic = create_generator(symbolic_id)
    word = create_generator(word_id)
    assert symbolic.structure_family == word.structure_family
    assert symbolic.seed_scope == word.seed_scope
    for index in range(3):
        seed = derive_seed(31, symbolic.seed_scope, index)
        first = symbolic.generate(rng_for(seed), 5)
        second = word.generate(rng_for(seed), 5)
        assert first.problem_spec == second.problem_spec
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem


@pytest.mark.parametrize("generator_id", FAMILY_IDS)
def test_depth5_capacity_and_prompt_hygiene(generator_id: str) -> None:
    from mathfactory.seeding import derive_seed, rng_for

    create_generator, _ = _load_registry()
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(1016, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))

    placeholder = re.compile(r"(?<![\\A-Za-z])\{([a-z_][a-z0-9_]{2,})\}")
    for difficulty in (1, 5, 10):
        for index in range(10):
            problem = generator.generate(
                rng_for(derive_seed(82, generator.seed_scope, index)),
                difficulty,
            )
            assert '"mode":' not in problem.problem
            assert "construction mode" not in problem.problem
            assert "mode is" not in problem.problem
            assert placeholder.search(problem.problem) is None
            if generator_id.startswith("msc06"):
                lowered = problem.problem.lower()
                assert "chain" not in lowered
                assert "divisor" not in lowered
                assert "product" not in lowered
                assert "boolean" not in lowered


def test_depth5_automata_known_trace_and_minimization() -> None:
    _, create_verifier = _load_registry()
    verifier = create_verifier("msc03_automata_language_verifier_v1")
    answer, _ = verifier.derive_solution(
        {
            "spec_version": 1,
            "task_type": "finite_automaton",
            "inputs": {
                "states": 3,
                "alphabet": ["a"],
                "transition_table": [[1], [2], [1]],
                "start": 0,
                "accepting": [0, 2],
                "input_word": "aa",
            },
        }
    )
    assert answer == {
        "dfa_trace": [0, 1, 2],
        "accepted": True,
        "reachable_states": [0, 1, 2],
        "minimal_state_count": 2,
    }


def test_depth5_heyting_chain_known_values() -> None:
    _, create_verifier = _load_registry()
    verifier = create_verifier("msc06_heyting_lattice_verifier_v1")
    elements = [0, 1, 2]
    answer, _ = verifier.derive_solution(
        {
            "spec_version": 1,
            "task_type": "heyting_lattice",
            "inputs": {
                "elements": elements,
                "order_pairs": [
                    [left, right] for left in elements for right in elements if left <= right
                ],
                "a": 1,
                "b": 0,
            },
        }
    )
    assert answer == {
        "meet_a_b": 0,
        "join_a_b": 1,
        "relative_pseudocomplement": 0,
        "negation": 0,
        "double_negation": 2,
        "excluded_middle": False,
        "top": 2,
        "bottom": 0,
    }


def test_depth5_finite_category_known_functions() -> None:
    _, create_verifier = _load_registry()
    verifier = create_verifier("msc18_finite_category_verifier_v1")
    objects = [
        {"name": "E", "elements": []},
        {"name": "A", "elements": [0]},
        {"name": "B", "elements": [0, 1]},
    ]
    morphisms = [
        {"name": "id_E", "domain": "E", "codomain": "E", "mapping": []},
        {"name": "e_A", "domain": "E", "codomain": "A", "mapping": []},
        {"name": "e_B", "domain": "E", "codomain": "B", "mapping": []},
        {"name": "id_A", "domain": "A", "codomain": "A", "mapping": [0]},
        {"name": "p0", "domain": "A", "codomain": "B", "mapping": [0]},
        {"name": "p1", "domain": "A", "codomain": "B", "mapping": [1]},
        {"name": "u_B", "domain": "B", "codomain": "A", "mapping": [0, 0]},
        {"name": "id_B", "domain": "B", "codomain": "B", "mapping": [0, 1]},
        {"name": "c0", "domain": "B", "codomain": "B", "mapping": [0, 0]},
        {"name": "c1", "domain": "B", "codomain": "B", "mapping": [1, 1]},
        {"name": "swap", "domain": "B", "codomain": "B", "mapping": [1, 0]},
    ]
    answer, _ = verifier.derive_solution(
        {
            "spec_version": 1,
            "task_type": "finite_category",
            "inputs": {
                "objects": objects,
                "morphisms": morphisms,
                "pullback_queries": [["p0", "p1"], ["u_B", "u_B"]],
                "composition_queries": [
                    ["p0", "u_B"],
                    ["u_B", "p1"],
                    ["swap", "swap"],
                    ["id_A", "p0"],
                ],
            },
        }
    )
    assert answer["initial_objects"] == ["E"]
    assert answer["terminal_objects"] == ["A"]
    classes = {entry["name"]: entry for entry in answer["morphism_classes"]}
    assert classes["p0"] == {
        "name": "p0",
        "monic": True,
        "epic": False,
        "iso": False,
    }
    assert classes["u_B"] == {
        "name": "u_B",
        "monic": False,
        "epic": True,
        "iso": False,
    }
    assert classes["swap"] == {
        "name": "swap",
        "monic": True,
        "epic": True,
        "iso": True,
    }
    assert answer["pullbacks"] == [
        {"f": "p0", "g": "p1", "pairs": [], "cardinality": 0},
        {
            "f": "u_B",
            "g": "u_B",
            "pairs": [[0, 0], [0, 1], [1, 0], [1, 1]],
            "cardinality": 4,
        },
    ]
