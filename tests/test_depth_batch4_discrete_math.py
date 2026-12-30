from __future__ import annotations

import json
from collections.abc import Iterable

import pytest

from mathfactory.generators import relations_combinatorics_depth4 as _generator_plugins  # noqa: F401
from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.verification import CandidateParseError
from mathfactory.verifiers import relations_combinatorics_depth4 as _verifier_plugins  # noqa: F401

FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "msc03_relation_theory_family": (
        "msc03_relation_theory_v1",
        "msc03_relation_theory_word_v1",
        ("03E20",),
    ),
    "msc05_partition_hooks_family": (
        "msc05_partition_hooks_v1",
        "msc05_partition_hooks_word_v1",
        ("05E10",),
    ),
    "msc68_string_algorithm_family": (
        "msc68_string_algorithm_v1",
        "msc68_string_algorithm_word_v1",
        ("68R15",),
    ),
}


def _generator_ids() -> Iterable[str]:
    for symbolic, word, _ in FAMILIES.values():
        yield symbolic
        yield word


def _derive(verifier_id: str, task_type: str, inputs: dict[str, object]) -> dict[str, object]:
    return create_verifier(verifier_id).derive_solution(
        {"spec_version": 1, "task_type": task_type, "inputs": inputs}
    )[0]


@pytest.mark.parametrize("generator_id", tuple(_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch4_discrete_l3_contract(generator_id: str, difficulty: int) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed = derive_seed(2029, generator.seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert generator._render(problem.problem_spec) == problem.problem
    for step in problem.solution_steps:
        assert isinstance(json.loads(step), dict)
        assert "step" in json.loads(step)

    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    assert "steps_verified" in result.checks
    assert verifier.verify(problem, problem.final_answer).passed
    assert not verifier.verify(
        problem,
        _mutated_candidate(problem),
        problem.solution_steps,
    ).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        (*problem.solution_steps, "extra unverified step"),
    ).passed


@pytest.mark.parametrize("generator_id", tuple(_generator_ids()))
def test_depth_batch4_discrete_every_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    problem = generator.generate(rng_for(derive_seed(77, generator.seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,data", tuple(FAMILIES.items()))
def test_depth_batch4_discrete_framing_parity_and_capacity(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assert set(symbolic.msc_codes) == set(data[2])
    for index in range(5):
        seed = derive_seed(19, family, index)
        first = symbolic.generate(rng_for(seed), 5)
        second = word.generate(rng_for(seed), 5)
        assert first.problem_spec == second.problem_spec
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem
        assert '"mode":' not in first.problem
        assert '"mapping":' not in first.problem
        assert '"partition":' not in first.problem
        assert '"power_exponents":' not in first.problem

    keys = {
        symbolic.generate(rng_for(derive_seed(1014, family, index)), 10).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120


def test_relation_closures_function_classification_and_bad_inputs() -> None:
    relation = _derive(
        "msc03_relation_theory_verifier_v1",
        "finite_relation",
        {"n": 3, "relation": [[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]]},
    )
    assert relation["is_equivalence"] is True
    assert relation["equivalence_classes"] == [[0, 1], [2]]

    path = _derive(
        "msc03_relation_theory_verifier_v1",
        "finite_relation",
        {"n": 3, "relation": [[0, 1], [1, 2]]},
    )
    assert path["reflexive_closure"] == [[0, 0], [0, 1], [1, 1], [1, 2], [2, 2]]
    assert path["symmetric_closure"] == [[0, 1], [1, 0], [1, 2], [2, 1]]
    assert path["transitive_closure"] == [[0, 1], [0, 2], [1, 2]]
    assert path["is_equivalence"] is False

    function = _derive(
        "msc03_relation_theory_verifier_v1",
        "finite_relation",
        {
            "mode": "function",
            "domain_size": 4,
            "codomain_size": 4,
            "mapping": [0, 2, 2, 3],
        },
    )
    assert function == {
        "image": [0, 2, 3],
        "fibers": [[0], [], [1, 2], [3]],
        "injective": False,
        "surjective": False,
        "bijective": False,
    }

    for inputs in (
        {"n": 2, "relation": [[0, 2]]},
        {"n": 2, "relation": [[0, 1], [0, 1]]},
        {"mode": "function", "domain_size": 2, "codomain_size": 2, "mapping": [0]},
        {"mode": "function", "domain_size": 2, "codomain_size": 2, "mapping": [0, 2]},
    ):
        with pytest.raises(CandidateParseError):
            _derive("msc03_relation_theory_verifier_v1", "finite_relation", inputs)


def test_partition_hooks_power_sums_and_bad_partitions() -> None:
    answer = _derive(
        "msc05_partition_hooks_verifier_v1",
        "partition_hooks",
        {"partition": [3, 2, 1], "point": [2, 3], "power_exponents": [2, -1, 0]},
    )
    assert answer["conjugate"] == [3, 2, 1]
    assert answer["hook_lengths"] == [[5, 3, 1], [3, 1], [1]]
    assert answer["hook_product"] == 45
    assert answer["standard_tableau_count"] == 16
    assert answer["power_sums"] == ["13", "5/6", "2"]

    for inputs in (
        {"partition": [2, 3], "point": [1], "power_exponents": [2]},
        {"partition": [2, 0], "point": [1], "power_exponents": [2]},
        {"partition": [2, 1], "point": [0], "power_exponents": [-1]},
        {"partition": [2, 1], "point": [1], "power_exponents": [99]},
    ):
        with pytest.raises(CandidateParseError):
            _derive("msc05_partition_hooks_verifier_v1", "partition_hooks", inputs)


def test_string_algorithm_alignment_kmp_and_bounds() -> None:
    answer = _derive(
        "msc68_string_algorithm_verifier_v1",
        "string_algorithm",
        {"source": "kitten", "target": "sitting", "pattern": "ababa"},
    )
    assert answer["edit_distance"] == 3
    assert answer["prefix_function"] == [0, 0, 1, 2, 3]
    assert answer["shortest_period"] == 2
    alignment = answer["alignment"]
    assert [record["op"] for record in alignment].count("insertion") == 1
    assert [record["op"] for record in alignment].count("substitution") == 2
    assert [record["op"] for record in alignment].count("match") == 4
    assert all(set(record) == {"op", "source_char", "target_char"} for record in alignment)

    empty = _derive(
        "msc68_string_algorithm_verifier_v1",
        "string_algorithm",
        {"source": "", "target": "", "pattern": ""},
    )
    assert empty == {
        "edit_distance": 0,
        "alignment": [],
        "prefix_function": [],
        "shortest_period": 0,
    }

    for inputs in (
        {"source": "A", "target": "a", "pattern": "a"},
        {"source": "a" * 21, "target": "", "pattern": "a"},
        {"source": "a", "target": "a", "pattern": "a1"},
    ):
        with pytest.raises(CandidateParseError):
            _derive("msc68_string_algorithm_verifier_v1", "string_algorithm", inputs)


def test_difficulty_scaling_and_no_raw_json_construction_fields() -> None:
    for family, (symbolic_id, _, _) in FAMILIES.items():
        generator = create_generator(symbolic_id)
        low_sizes: list[int] = []
        high_sizes: list[int] = []
        for index in range(20):
            low = generator.generate(rng_for(derive_seed(51, family, index)), 1)
            high = generator.generate(rng_for(derive_seed(51, family, index)), 10)
            low_inputs = low.problem_spec["inputs"]
            high_inputs = high.problem_spec["inputs"]
            if family.startswith("msc03"):
                low_sizes.append(low_inputs.get("n", low_inputs.get("domain_size")))
                high_sizes.append(high_inputs.get("n", high_inputs.get("domain_size")))
            elif family.startswith("msc05"):
                low_sizes.append(sum(low_inputs["partition"]))
                high_sizes.append(sum(high_inputs["partition"]))
            else:
                low_sizes.append(len(low_inputs["source"]) + len(low_inputs["target"]))
                high_sizes.append(len(high_inputs["source"]) + len(high_inputs["target"]))
        assert max(low_sizes) < min(high_sizes) or sum(high_sizes) > sum(low_sizes)
        for difficulty in (1, 5, 10):
            problem = generator.generate(rng_for(derive_seed(61, family, 0)), difficulty)
            assert '"source":' not in problem.problem
            assert '"target":' not in problem.problem
            assert '"pattern":' not in problem.problem
            assert "randomly" not in problem.problem.lower()
