from __future__ import annotations

import json
from typing import Any

import pytest

from mathfactory.generators.projective_metric_elliptic_depth6 import (
    EllipticFiniteDifferenceGenerator,
    EllipticFiniteDifferenceWordProblemGenerator,
    FiniteMetricGenerator,
    FiniteMetricWordProblemGenerator,
    ProjectivePlaneGenerator,
    ProjectivePlaneWordProblemGenerator,
)
from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.verifiers.projective_metric_elliptic_depth6 import (
    EllipticFiniteDifferenceVerifier,
    FiniteMetricVerifier,
    ProjectivePlaneVerifier,
)

FAMILIES: tuple[
    tuple[type[Any], type[Any], type[Any], str, str, str],
    ...,
] = (
    (
        ProjectivePlaneGenerator,
        ProjectivePlaneWordProblemGenerator,
        ProjectivePlaneVerifier,
        "projective_plane",
        "51A20",
        "msc51_projective_plane_family",
    ),
    (
        FiniteMetricGenerator,
        FiniteMetricWordProblemGenerator,
        FiniteMetricVerifier,
        "finite_metric_space",
        "54E35",
        "msc54_finite_metric_family",
    ),
    (
        EllipticFiniteDifferenceGenerator,
        EllipticFiniteDifferenceWordProblemGenerator,
        EllipticFiniteDifferenceVerifier,
        "elliptic_finite_difference",
        "65N06",
        "msc65_elliptic_fd_family",
    ),
)


def _generator_classes() -> tuple[type[Any], ...]:
    return tuple(
        generator_class
        for symbolic, word, _verifier, _task, _code, _family in FAMILIES
        for generator_class in (symbolic, word)
    )


def _derive(verifier: Any, task_type: str, inputs: dict[str, Any]) -> Any:
    answer, _steps = verifier.derive_solution(
        {
            "spec_version": 1,
            "task_type": task_type,
            "inputs": inputs,
        }
    )
    return answer


def test_projective_plane_cross_products_and_incidences() -> None:
    answer = _derive(
        ProjectivePlaneVerifier(),
        "projective_plane",
        {
            "p": 5,
            "P": [1, 0, 0],
            "Q": [0, 1, 0],
            "l1": [0, 0, 1],
            "l2": [1, 1, 1],
        },
    )
    assert answer == {
        "point_p_canonical": [1, 0, 0],
        "point_q_canonical": [0, 1, 0],
        "line_through_pq": [0, 0, 1],
        "line_intersection": [1, 4, 0],
        "p_on_l1": True,
        "q_on_l1": True,
        "line_through_pq_contains_p": True,
        "line_through_pq_contains_q": True,
        "collinearity_holds": True,
        "plane_size": 31,
    }


def test_finite_metric_axioms_eccentricities_and_balls() -> None:
    answer = _derive(
        FiniteMetricVerifier(),
        "finite_metric_space",
        {
            "distance_matrix": [
                [0, 1, 2],
                [1, 0, 1],
                [2, 1, 0],
            ],
            "open_ball_queries": [[0, 1], [1, 2]],
            "closed_ball_queries": [[0, 2], [2, 0]],
        },
    )
    assert answer == {
        "symmetry": True,
        "zero_diagonal": True,
        "nonnegative": True,
        "triangle_inequality": True,
        "metric_valid": True,
        "diameter": "2",
        "eccentricities": ["2", "1", "2"],
        "radius": "1",
        "center_set": [1],
        "open_balls": [[0], [0, 1, 2]],
        "closed_balls": [[0, 1, 2], [2]],
    }


def test_nonmetric_distance_table_is_reported_not_rejected() -> None:
    answer = _derive(
        FiniteMetricVerifier(),
        "finite_metric_space",
        {
            "distance_matrix": [
                [0, 1, 5],
                [1, 0, 1],
                [5, 1, 0],
            ],
            "open_ball_queries": [],
            "closed_ball_queries": [],
        },
    )
    assert answer["triangle_inequality"] is False
    assert answer["metric_valid"] is False
    assert answer["diameter"] == "5"
    assert answer["eccentricities"] == ["5", "1", "5"]
    assert answer["radius"] == "1"
    assert answer["center_set"] == [1]


def test_elliptic_poisson_solution_and_residuals() -> None:
    answer = _derive(
        EllipticFiniteDifferenceVerifier(),
        "elliptic_finite_difference",
        {
            "n": 2,
            "h": 1,
            "boundary_values": [
                [0, 0, 0, 0],
                [1, 1, 1, 1],
                [4, 4, 4, 4],
                [9, 9, 9, 9],
            ],
            "source": [[2, 2], [2, 2]],
        },
    )
    assert answer == {
        "solution": [["1", "1"], ["4", "4"]],
        "stencil_residuals": [["2", "2"], ["2", "2"]],
        "source_residuals": [["0", "0"], ["0", "0"]],
        "max_residual_zero": True,
        "dirichlet_holds": True,
    }


@pytest.mark.parametrize("generator_class", _generator_classes())
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch6_l3_contract_and_rlvr(
    generator_class: type[Any],
    difficulty: int,
) -> None:
    generator = generator_class()
    verifier = {
        "msc51_projective_plane": ProjectivePlaneVerifier,
        "msc54_finite_metric": FiniteMetricVerifier,
        "msc65_elliptic_fd": EllipticFiniteDifferenceVerifier,
    }[generator.generator_id.rsplit("_v1", 1)[0].removesuffix("_word")]()
    seed = derive_seed(2030, generator.seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert problem.solution_steps
    assert generator._render(problem.problem_spec) == problem.problem
    for step in problem.solution_steps:
        parsed = json.loads(step)
        assert isinstance(parsed, dict) and "step" in parsed

    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    assert "steps_verified" in result.checks

    l2 = verifier.verify(problem, problem.final_answer)
    assert l2.passed
    assert l2.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC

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


@pytest.mark.parametrize("generator_class", _generator_classes())
def test_depth_batch6_every_intermediate_step_is_checked(
    generator_class: type[Any],
) -> None:
    generator = generator_class()
    verifier = {
        "msc51_projective_plane": ProjectivePlaneVerifier,
        "msc54_finite_metric": FiniteMetricVerifier,
        "msc65_elliptic_fd": EllipticFiniteDifferenceVerifier,
    }[generator.generator_id.rsplit("_v1", 1)[0].removesuffix("_word")]()
    seed = derive_seed(83, generator.seed_scope, 0)
    problem = generator.generate(rng_for(seed), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family_data", FAMILIES)
def test_depth_batch6_framing_parity_and_family(
    family_data: tuple[type[Any], type[Any], type[Any], str, str, str],
) -> None:
    symbolic_class, word_class, _verifier, _task, _code, family = family_data
    symbolic = symbolic_class()
    word = word_class()
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    for index in range(3):
        seed = derive_seed(22, family, index)
        first = symbolic.generate(rng_for(seed), 5)
        second = word.generate(rng_for(seed), 5)
        assert first.problem_spec == second.problem_spec
        assert first.spec_hash == second.spec_hash
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem


@pytest.mark.parametrize("family_data", FAMILIES)
def test_depth_batch6_subbranch_codes(
    family_data: tuple[type[Any], type[Any], type[Any], str, str, str],
) -> None:
    symbolic_class, _word_class, _verifier, _task, code, _family = family_data
    generator = symbolic_class()
    problem = generator.generate(rng_for(derive_seed(9, generator.seed_scope, 0)), 3)
    assert set(problem.msc_codes) == {code}
    assert problem.problem_spec is not None
    assert problem.problem_spec["task_type"] == _task


@pytest.mark.parametrize(
    "generator_class",
    tuple(family[0] for family in FAMILIES),
)
def test_depth_batch6_high_difficulty_structure_capacity(
    generator_class: type[Any],
) -> None:
    generator = generator_class()
    keys = {
        generator.generate(
            rng_for(derive_seed(1016, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator.generator_id, len(keys))


@pytest.mark.parametrize("generator_class", _generator_classes())
def test_depth_batch6_prompts_and_payloads_are_compact(
    generator_class: type[Any],
) -> None:
    generator = generator_class()
    for difficulty in (1, 5, 10):
        for index in range(10):
            problem = generator.generate(
                rng_for(derive_seed(84, generator.seed_scope, index)),
                difficulty,
            )
            assert '"mode":' not in problem.problem
            assert "construction mode" not in problem.problem
            assert "mode is" not in problem.problem
            assert "{" not in problem.problem
            assert "}" not in problem.problem
            assert len(problem.final_answer) <= 4096
            assert sum(len(step) for step in problem.solution_steps) <= 4096
