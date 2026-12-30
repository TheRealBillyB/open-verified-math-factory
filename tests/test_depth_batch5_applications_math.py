from __future__ import annotations

import json
import re

import pytest

from mathfactory.generators.applications_algorithms_depth5 import (
    CombinatorialAlgorithmGenerator,
    CombinatorialAlgorithmWordProblemGenerator,
    FTCSHeatGenerator,
    FTCSHeatWordProblemGenerator,
    QueueingModelGenerator,
    QueueingModelWordProblemGenerator,
)
from mathfactory.models import VerificationLevel
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.verification import CandidateParseError
from mathfactory.verifiers.applications_algorithms_depth5 import (
    CombinatorialAlgorithmVerifier,
    FTCSHeatVerifier,
    QueueingModelVerifier,
)

FAMILIES = (
    (
        "msc60_queueing_model_family",
        QueueingModelGenerator,
        QueueingModelWordProblemGenerator,
        QueueingModelVerifier,
        ("60K25",),
    ),
    (
        "msc65_ftcs_heat_family",
        FTCSHeatGenerator,
        FTCSHeatWordProblemGenerator,
        FTCSHeatVerifier,
        ("65M06",),
    ),
    (
        "msc68_combinatorial_algorithm_family",
        CombinatorialAlgorithmGenerator,
        CombinatorialAlgorithmWordProblemGenerator,
        CombinatorialAlgorithmVerifier,
        ("68W40",),
    ),
)


def _derive(verifier, task_type, inputs):
    return verifier.derive_solution({"spec_version": 1, "task_type": task_type, "inputs": inputs})[
        0
    ]


@pytest.mark.parametrize("family,symbolic_cls,word_cls,verifier_cls,codes", FAMILIES)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_applications_algorithms_l3_contract(
    family, symbolic_cls, word_cls, verifier_cls, codes, difficulty
):
    symbolic = symbolic_cls()
    word = word_cls()
    verifier = verifier_cls()
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assert symbolic.msc_codes == codes
    for index in range(10):
        seed = derive_seed(2030, family, index)
        first = symbolic.generate(rng_for(seed), difficulty)
        second = word.generate(rng_for(seed), difficulty)
        assert first.problem_spec == second.problem_spec
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem
        assert '"mode":' not in first.problem
        assert "construction mode" not in first.problem
        assert "mode is" not in first.problem
        for step in first.solution_steps:
            assert isinstance(json.loads(step), dict)
            assert "step" in json.loads(step)
        result = verifier.verify(first, first.final_answer, first.solution_steps)
        assert result.passed, result.errors
        assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
        assert verifier.verify(first, first.final_answer).passed
        assert not verifier.verify(
            first,
            first.final_answer + "__incorrect",
            first.solution_steps,
        ).passed
        for step_index in range(len(first.solution_steps)):
            corrupted = list(first.solution_steps)
            corrupted[step_index] = '{"step":"corrupted","value":-999999}'
            assert not verifier.verify(first, first.final_answer, corrupted).passed


@pytest.mark.parametrize("family,symbolic_cls,word_cls,verifier_cls,codes", FAMILIES)
def test_applications_algorithms_capacity(family, symbolic_cls, word_cls, verifier_cls, codes):
    symbolic = symbolic_cls()
    keys = {
        symbolic.generate(rng_for(derive_seed(1016, family, index)), 10).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (family, len(keys))


def test_prompts_have_no_placeholders():
    placeholder = re.compile(r"(?<![\\A-Za-z])\{([a-z_][a-z0-9_]{2,})\}")
    for _family, symbolic_cls, word_cls, _verifier_cls, _codes in FAMILIES:
        for generator in (symbolic_cls(), word_cls()):
            for difficulty in (1, 5, 10):
                problem = generator.generate(
                    rng_for(derive_seed(91, generator.seed_scope, 0)),
                    difficulty,
                )
                assert placeholder.search(problem.problem) is None, problem.problem


def test_queueing_mm1_mm1k_and_critical_load():
    verifier = QueueingModelVerifier()
    mm1 = _derive(
        verifier,
        "queueing_model",
        {"mode": "mm1", "lambda": 1, "mu": 2, "state_count": 3},
    )
    assert mm1 == {
        "traffic_intensity": "1/2",
        "steady_state": ["1/2", "1/4", "1/8", "1/16"],
        "blocking_probability": "0",
        "mean_queue_length": "1",
        "mean_wait": "1",
        "effective_arrival_rate": "1",
        "little_law_holds": True,
        "little_law_difference": "0",
    }
    finite = _derive(
        verifier,
        "queueing_model",
        {"mode": "mm1k", "lambda": 1, "mu": 2, "capacity": 1},
    )
    assert finite["steady_state"] == ["2/3", "1/3"]
    assert finite["blocking_probability"] == "1/3"
    assert finite["mean_wait"] == "1/2"
    critical = _derive(
        verifier,
        "queueing_model",
        {"mode": "mm1k", "lambda": 2, "mu": 2, "capacity": 3},
    )
    assert critical["steady_state"] == ["1/4", "1/4", "1/4", "1/4"]
    assert critical["mean_queue_length"] == "3/2"
    assert critical["mean_wait"] == "1"
    assert critical["little_law_holds"] is True
    with pytest.raises(CandidateParseError):
        _derive(
            verifier,
            "queueing_model",
            {"mode": "mm1", "lambda": 2, "mu": 1, "state_count": 3},
        )


def test_ftcs_stable_and_unstable_exact_evolution():
    verifier = FTCSHeatVerifier()
    stable = _derive(
        verifier,
        "ftcs_heat",
        {
            "alpha": 1,
            "dt": "1/8",
            "dx": 1,
            "interior_initial": [1, 0],
            "left_boundary": 0,
            "right_boundary": 0,
            "steps": 1,
        },
    )
    assert stable == {
        "diffusion_number": "1/8",
        "cfl_stable": True,
        "grid_evolution": [["1", "0"], ["3/4", "1/8"]],
    }
    unstable = _derive(
        verifier,
        "ftcs_heat",
        {
            "alpha": 1,
            "dt": 1,
            "dx": 1,
            "interior_initial": [1, 0],
            "left_boundary": 0,
            "right_boundary": 0,
            "steps": 2,
        },
    )
    assert unstable["cfl_stable"] is False
    assert unstable["grid_evolution"] == [["1", "0"], ["-1", "1"], ["2", "-2"]]


def test_knapsack_optimal_value_and_lexicographic_tie_break():
    verifier = CombinatorialAlgorithmVerifier()
    answer = _derive(
        verifier,
        "combinatorial_algorithm",
        {
            "mode": "knapsack",
            "capacity": 5,
            "items": [[2, 6], [5, 10], [3, 4]],
        },
    )
    assert answer == {"optimal_value": 10, "optimal_items": [0, 2]}
    empty = _derive(
        verifier,
        "combinatorial_algorithm",
        {"mode": "knapsack", "capacity": 2, "items": [[1, 0], [2, 0]]},
    )
    assert empty == {"optimal_value": 0, "optimal_items": []}


def test_huffman_lengths_kraft_and_merge_tie_break():
    verifier = CombinatorialAlgorithmVerifier()
    answer = _derive(
        verifier,
        "combinatorial_algorithm",
        {"mode": "huffman", "frequencies": [5, 2, 2, 1]},
    )
    assert answer["weighted_path_length"] == 18
    assert answer["code_lengths"] == [1, 2, 3, 3]
    assert answer["merge_history"] == [
        {"weight": 3, "min_leaf_index": 1},
        {"weight": 5, "min_leaf_index": 1},
        {"weight": 10, "min_leaf_index": 0},
    ]
    assert answer["kraft_sum"] == "1"
    single = _derive(
        verifier,
        "combinatorial_algorithm",
        {"mode": "huffman", "frequencies": [7]},
    )
    assert single == {
        "weighted_path_length": 0,
        "code_lengths": [0],
        "merge_history": [],
        "kraft_sum": "1",
    }
