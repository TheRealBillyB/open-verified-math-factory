from __future__ import annotations

import json
import re

import pytest

from mathfactory.generators.series_operators_depth6 import (
    CesaroSummabilityGenerator,
    CesaroSummabilityWordProblemGenerator,
    FourierSeries2DGenerator,
    FourierSeries2DWordProblemGenerator,
    LinearOperatorGenerator,
    LinearOperatorWordProblemGenerator,
)
from mathfactory.models import VerificationLevel
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.verification import CandidateParseError
from mathfactory.verifiers.series_operators_depth6 import (
    CesaroSummabilityVerifier,
    FourierSeries2DVerifier,
    LinearOperatorVerifier,
)

FAMILIES = (
    (
        CesaroSummabilityGenerator,
        CesaroSummabilityWordProblemGenerator,
        CesaroSummabilityVerifier,
    ),
    (
        FourierSeries2DGenerator,
        FourierSeries2DWordProblemGenerator,
        FourierSeries2DVerifier,
    ),
    (
        LinearOperatorGenerator,
        LinearOperatorWordProblemGenerator,
        LinearOperatorVerifier,
    ),
)


def _derive(verifier, task_type: str, inputs: dict[str, object]):
    return verifier.derive_solution({"spec_version": 1, "task_type": task_type, "inputs": inputs})[
        0
    ]


@pytest.mark.parametrize("symbolic_cls,word_cls,verifier_cls", FAMILIES)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_series_operator_l3_contract_and_framing_parity(
    symbolic_cls, word_cls, verifier_cls, difficulty
) -> None:
    symbolic = symbolic_cls()
    word = word_cls()
    verifier = verifier_cls()
    assert symbolic.structure_family == word.structure_family
    assert symbolic.seed_scope == word.seed_scope
    for index in range(10):
        seed = derive_seed(2031, symbolic.seed_scope, index)
        first = symbolic.generate(rng_for(seed), difficulty)
        second = word.generate(rng_for(seed), difficulty)
        assert first.problem_spec == second.problem_spec
        assert first.spec_hash == second.spec_hash
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem
        assert len(first.solution_steps) == 3
        for step in first.solution_steps:
            parsed = json.loads(step)
            assert isinstance(parsed, dict) and "step" in parsed
        result = verifier.verify(first, first.final_answer, first.solution_steps)
        assert result.passed, result.errors
        assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
        assert "steps_verified" in result.checks
        assert verifier.verify(first, first.final_answer).passed
        for step_index in range(len(first.solution_steps)):
            corrupted = list(first.solution_steps)
            corrupted[step_index] = '{"step":"corrupted","value":-999999}'
            assert not verifier.verify(first, first.final_answer, corrupted).passed
        assert not verifier.verify(
            first,
            first.final_answer,
            (*first.solution_steps, "extra unverified step"),
        ).passed


@pytest.mark.parametrize("symbolic_cls,word_cls,verifier_cls", FAMILIES)
def test_series_operator_capacity_and_difficulty_scaling(
    symbolic_cls, word_cls, verifier_cls
) -> None:
    generator = symbolic_cls()
    keys = {
        generator.generate(
            rng_for(derive_seed(1017, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator.generator_id, len(keys))

    low_sizes: list[int] = []
    high_sizes: list[int] = []
    for index in range(20):
        low = generator.generate(rng_for(derive_seed(51, generator.seed_scope, index)), 1)
        high = generator.generate(
            rng_for(derive_seed(51, generator.seed_scope, index)),
            10,
        )
        low_inputs = low.problem_spec["inputs"]
        high_inputs = high.problem_spec["inputs"]
        if generator.generator_id.startswith("msc40"):
            low_sizes.append(len(low_inputs["period_values"]) + low_inputs["n_terms"])
            high_sizes.append(len(high_inputs["period_values"]) + high_inputs["n_terms"])
        elif generator.generator_id.startswith("msc42"):
            low_sizes.append(len(low_inputs["terms_f"]) + len(low_inputs["terms_g"]))
            high_sizes.append(len(high_inputs["terms_f"]) + len(high_inputs["terms_g"]))
        else:
            low_sizes.append(len(low_inputs["A"]) + len(low_inputs["test_vectors"]))
            high_sizes.append(len(high_inputs["A"]) + len(high_inputs["test_vectors"]))
    assert max(low_sizes) < min(high_sizes)


def test_cesaro_alternating_and_nonalternating_values() -> None:
    verifier = CesaroSummabilityVerifier()
    alternating = _derive(
        verifier,
        "cesaro_summability",
        {"period_values": [1, -1], "n_terms": 3},
    )
    assert alternating == {
        "sequence_terms": ["1", "-1", "1"],
        "partial_sums": ["1", "0", "1", "0"],
        "cesaro_means": ["1", "1/2", "2/3", "1/2"],
        "cesaro_limit": "1/2",
        "limit_identity": "lim sigma_n = 1/2",
    }
    nonalternating = _derive(
        verifier,
        "cesaro_summability",
        {"period_values": [1, 2, -3], "n_terms": 2},
    )
    assert nonalternating == {
        "sequence_terms": ["1", "2"],
        "partial_sums": ["1", "3", "0"],
        "cesaro_means": ["1", "2", "4/3"],
        "cesaro_limit": "4/3",
        "limit_identity": "lim sigma_n = 4/3",
    }


def test_fourier_duplicate_modes_orthogonality_and_parseval() -> None:
    verifier = FourierSeries2DVerifier()
    answer = _derive(
        verifier,
        "fourier_series_2d",
        {
            "terms_f": [
                [1, [0, 0]],
                [1, [0, 0]],
                ["1/2", [1, -1]],
                [2, [1, 1]],
                [-2, [1, 1]],
            ],
            "terms_g": [[3, [0, 0]], [-1, [1, -1]], [4, [2, 2]]],
        },
    )
    assert answer == {
        "coefficients_f": [["2", [0, 0]], ["1/2", [1, -1]]],
        "coefficients_g": [["3", [0, 0]], ["-1", [1, -1]], ["4", [2, 2]]],
        "inner_product": "11/2",
        "energy_f": "17/4",
        "energy_g": "26",
        "parseval_energy": "17/4",
        "parseval_holds": True,
    }


def test_operator_normal_projection_and_nonprojection_values() -> None:
    verifier = LinearOperatorVerifier()
    normal_projection = _derive(
        verifier,
        "special_linear_operator",
        {
            "A": [[0, 1], [-1, 0]],
            "P": [["1/2", "1/2"], ["1/2", "1/2"]],
            "test_vectors": [[1, 0], [0, 2]],
        },
    )
    assert normal_projection == {
        "adjoint_A": [["0", "-1"], ["1", "0"]],
        "commutator": [["0", "0"], ["0", "0"]],
        "normal": True,
        "idempotent_defect": [["0", "0"], ["0", "0"]],
        "symmetry_defect": [["0", "0"], ["0", "0"]],
        "is_orthogonal_projection": True,
        "projected_vectors": [["1/2", "1/2"], ["1", "1"]],
    }

    nonnormal = _derive(
        verifier,
        "special_linear_operator",
        {
            "A": [[1, 1], [0, 1]],
            "P": [[1, 1], [0, 0]],
            "test_vectors": [[1, 0]],
        },
    )
    assert nonnormal == {
        "adjoint_A": [["1", "0"], ["1", "1"]],
        "commutator": [["1", "0"], ["0", "-1"]],
        "normal": False,
        "idempotent_defect": [["0", "0"], ["0", "0"]],
        "symmetry_defect": [["0", "1"], ["-1", "0"]],
        "is_orthogonal_projection": False,
        "projected_vectors": [["1", "0"]],
    }


def test_generated_operator_cases_cover_normal_and_projection_variants() -> None:
    generator = LinearOperatorGenerator()
    normal_seen: set[bool] = set()
    projection_seen: set[bool] = set()
    for index in range(60):
        problem = generator.generate(
            rng_for(derive_seed(91, generator.seed_scope, index)),
            10,
        )
        answer = json.loads(problem.final_answer)
        normal_seen.add(answer["normal"])
        projection_seen.add(answer["is_orthogonal_projection"])
    assert normal_seen == {False, True}
    assert projection_seen == {False, True}


def test_verifiers_reject_out_of_bounds_specs() -> None:
    cesaro = CesaroSummabilityVerifier()
    with pytest.raises(CandidateParseError):
        _derive(cesaro, "cesaro_summability", {"period_values": [], "n_terms": 3})
    with pytest.raises(CandidateParseError):
        _derive(
            cesaro,
            "cesaro_summability",
            {"period_values": [1, -1], "n_terms": 0},
        )

    fourier = FourierSeries2DVerifier()
    with pytest.raises(CandidateParseError):
        _derive(
            fourier,
            "fourier_series_2d",
            {"terms_f": [[1, [9, 0]]], "terms_g": []},
        )

    operator = LinearOperatorVerifier()
    with pytest.raises(CandidateParseError):
        _derive(
            operator,
            "special_linear_operator",
            {"A": [[1, 0], [0, 1]], "P": [[1]], "test_vectors": [[1, 0]]},
        )


def test_prompts_have_no_placeholders_or_construction_spoilers() -> None:
    placeholder = re.compile(r"(?<![\\A-Za-z])\{([a-z_][a-z0-9_]{2,})\}")
    for symbolic_cls, word_cls, _verifier_cls in FAMILIES:
        for generator in (symbolic_cls(), word_cls()):
            for difficulty in (1, 5, 10):
                for index in range(10):
                    problem = generator.generate(
                        rng_for(derive_seed(86, generator.seed_scope, index)),
                        difficulty,
                    )
                    assert '"mode":' not in problem.problem
                    assert "construction mode" not in problem.problem
                    assert "mode is" not in problem.problem
                    assert placeholder.search(problem.problem) is None
