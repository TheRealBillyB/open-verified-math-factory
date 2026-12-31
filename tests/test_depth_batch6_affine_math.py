from __future__ import annotations

import json
from typing import Any

import pytest

from mathfactory.generators.affine_measure_delay_depth6 import (
    AffineGroupGenerator,
    AffineGroupWordProblemGenerator,
    DelayEquationGenerator,
    DelayEquationWordProblemGenerator,
    MeasurePreservingMapGenerator,
    MeasurePreservingMapWordProblemGenerator,
)
from mathfactory.models import VerificationLevel
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.verification import CandidateParseError
from mathfactory.verifiers.affine_measure_delay_depth6 import (
    AffineGroupVerifier,
    DelayEquationVerifier,
    MeasurePreservingMapVerifier,
)

FAMILIES = (
    (
        "msc20_affine_group_family",
        AffineGroupGenerator,
        AffineGroupWordProblemGenerator,
        AffineGroupVerifier,
        ("20E22",),
    ),
    (
        "msc28_measure_preserving_family",
        MeasurePreservingMapGenerator,
        MeasurePreservingMapWordProblemGenerator,
        MeasurePreservingMapVerifier,
        ("28D05",),
    ),
    (
        "msc34_delay_equation_family",
        DelayEquationGenerator,
        DelayEquationWordProblemGenerator,
        DelayEquationVerifier,
        ("34K06",),
    ),
)


def _derive(verifier: Any, task_type: str, inputs: dict[str, Any]) -> Any:
    answer, _ = verifier.derive_solution(
        {"spec_version": 1, "task_type": task_type, "inputs": inputs},
    )
    return answer


@pytest.mark.parametrize("family,symbolic_cls,word_cls,verifier_cls,codes", FAMILIES)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_contract_and_framing_parity(
    family: str,
    symbolic_cls: type,
    word_cls: type,
    verifier_cls: type,
    codes: tuple[str, ...],
    difficulty: int,
) -> None:
    symbolic = symbolic_cls()
    word = word_cls()
    verifier = verifier_cls()
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assert symbolic.msc_codes == codes
    for index in range(10):
        seed = derive_seed(2030, family, difficulty * 100 + index)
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
            parsed = json.loads(step)
            assert isinstance(parsed, dict) and "step" in parsed
        result = verifier.verify(first, first.final_answer, first.solution_steps)
        assert result.passed, result.errors
        assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
        assert verifier.verify(first, first.final_answer).passed
        for step_index in range(len(first.solution_steps)):
            corrupted = list(first.solution_steps)
            corrupted[step_index] = '{"step":"corrupted","value":-999999}'
            assert not verifier.verify(first, first.final_answer, corrupted).passed


@pytest.mark.parametrize("family,symbolic_cls,word_cls,verifier_cls,codes", FAMILIES)
def test_high_difficulty_capacity(
    family: str,
    symbolic_cls: type,
    word_cls: type,
    verifier_cls: type,
    codes: tuple[str, ...],
) -> None:
    generator = symbolic_cls()
    keys = {
        generator.generate(
            rng_for(derive_seed(1017, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120


def test_affine_composition_inverse_order_and_action() -> None:
    answer = _derive(
        AffineGroupVerifier(),
        "affine_group",
        {"n": 7, "a": 3, "b": 2, "c": 5, "d": 4, "points": [0, 1, 6]},
    )
    assert answer == {
        "composition": [1, 0],
        "inverse": [5, 4],
        "multiplicative_order": 6,
        "action_on_points": [2, 5, 6],
    }


def test_affine_translation_order_uses_direct_iteration() -> None:
    answer = _derive(
        AffineGroupVerifier(),
        "affine_group",
        {"n": 9, "a": 1, "b": 3, "c": 2, "d": 1, "points": [1, 8]},
    )
    assert answer["composition"] == [2, 4]
    assert answer["inverse"] == [1, 6]
    assert answer["multiplicative_order"] == 3
    assert answer["action_on_points"] == [4, 2]


def test_measure_invariance_orbit_and_finite_birkhoff_average() -> None:
    answer = _derive(
        MeasurePreservingMapVerifier(),
        "measure_preserving_map",
        {
            "states": ["A", "B", "C"],
            "weights": [2, 2, 2],
            "T": [1, 2, 0],
            "events": [[0, 2], [1]],
            "start": 0,
            "orbit_steps": 2,
            "time_event": 0,
        },
    )
    assert answer == {
        "invariance_checks": [
            {
                "event": 0,
                "preimage": [1, 2],
                "measure_event": "2/3",
                "measure_preimage": "2/3",
                "holds": True,
            },
            {
                "event": 1,
                "preimage": [0],
                "measure_event": "1/3",
                "measure_preimage": "1/3",
                "holds": True,
            },
        ],
        "orbit": ["A", "B", "C"],
        "space_average": "2/3",
        "time_average": "2/3",
        "birkhoff_difference": "0",
        "birkhoff_holds": True,
    }


def test_measure_nonpreserving_permutation_reports_failed_invariance() -> None:
    answer = _derive(
        MeasurePreservingMapVerifier(),
        "measure_preserving_map",
        {
            "states": [0, 1],
            "weights": [1, 2],
            "T": [0, 1],
            "events": [[0]],
            "start": 0,
            "orbit_steps": 0,
            "time_event": 0,
        },
    )
    # The identity is measure preserving even when weights differ.
    assert answer["invariance_checks"][0]["holds"] is True
    answer = _derive(
        MeasurePreservingMapVerifier(),
        "measure_preserving_map",
        {
            "states": [0, 1],
            "weights": [1, 2],
            "T": [1, 0],
            "events": [[0]],
            "start": 0,
            "orbit_steps": 1,
            "time_event": 0,
        },
    )
    assert answer["invariance_checks"][0] == {
        "event": 0,
        "preimage": [1],
        "measure_event": "1/3",
        "measure_preimage": "2/3",
        "holds": False,
    }
    assert answer["orbit"] == [0, 1]
    assert answer["time_average"] == "1/2"
    assert answer["birkhoff_difference"] == "1/6"
    assert answer["birkhoff_holds"] is False


def test_delay_two_interval_polynomial_solution() -> None:
    answer = _derive(
        DelayEquationVerifier(),
        "delay_differential_equation",
        {
            "tau": 1,
            "a": 1,
            "phi": [1],
            "f": [0],
            "degree_bound": 2,
            "evaluation_points": [-1, 0, 1, 2],
        },
    )
    assert answer == {
        "interval_0": [["1", [0]], ["1", [1]]],
        "interval_1": [["2", [0]], ["1", [1]], ["1/2", [2]]],
        "continuity_at_0": "0",
        "continuity_at_tau": "0",
        "residual_0": [],
        "residual_1": [],
        "evaluations": ["1", "1", "2", "7/2"],
    }


def test_delay_rational_forcing_and_history() -> None:
    answer = _derive(
        DelayEquationVerifier(),
        "delay_differential_equation",
        {
            "tau": "1/2",
            "a": "1/3",
            "phi": [1, "1/2"],
            "f": ["1/3"],
            "degree_bound": 4,
            "evaluation_points": ["-1/4", "1/4", "3/4", "1"],
        },
    )
    assert answer["continuity_at_0"] == "0"
    assert answer["continuity_at_tau"] == "0"
    assert answer["residual_0"] == []
    assert answer["residual_1"] == []
    assert len(answer["evaluations"]) == 4
    assert all(value for value in answer["evaluations"])


def test_verifiers_reject_invalid_domains() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            AffineGroupVerifier(),
            "affine_group",
            {"n": 6, "a": 2, "b": 1, "c": 5, "d": 1, "points": []},
        )
    with pytest.raises(CandidateParseError):
        _derive(
            MeasurePreservingMapVerifier(),
            "measure_preserving_map",
            {
                "states": ["a", "b"],
                "weights": [1, 1],
                "T": [0, 0],
                "events": [[0]],
                "start": 0,
                "orbit_steps": 1,
                "time_event": 0,
            },
        )
    with pytest.raises(CandidateParseError):
        _derive(
            DelayEquationVerifier(),
            "delay_differential_equation",
            {"tau": 0, "a": 1, "phi": [1], "f": [0]},
        )
