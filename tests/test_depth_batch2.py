from __future__ import annotations

import json
from collections.abc import Iterable

import pytest

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory_rlvr import verify_answer, verify_answer_details

DEPTH2_FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "msc05_design_completion_family": (
        "msc05_design_completion_v1",
        "msc05_design_completion_word_v1",
        ("05B05",),
    ),
    "msc05_graph_spanning_paths_family": (
        "msc05_graph_spanning_paths_v1",
        "msc05_graph_spanning_paths_word_v1",
        ("05C05",),
    ),
    "msc05_turan_graph_family": (
        "msc05_turan_graph_v1",
        "msc05_turan_graph_word_v1",
        ("05D05",),
    ),
    "msc11_modular_sequence_family": (
        "msc11_modular_sequence_v1",
        "msc11_modular_sequence_word_v1",
        ("11B39",),
    ),
    "msc11_multiplicative_functions_family": (
        "msc11_multiplicative_functions_v1",
        "msc11_multiplicative_functions_word_v1",
        ("11N37",),
    ),
    "msc13_resultant_membership_family": (
        "msc13_resultant_membership_v1",
        "msc13_resultant_membership_word_v1",
        ("13P05",),
    ),
    "msc15_special_matrix_family": (
        "msc15_special_matrix_v1",
        "msc15_special_matrix_word_v1",
        ("15B05",),
    ),
    "msc20_finite_group_invariants_family": (
        "msc20_finite_group_invariants_v1",
        "msc20_finite_group_invariants_word_v1",
        ("20D05",),
    ),
    "msc26_sturm_root_count_family": (
        "msc26_sturm_root_count_v1",
        "msc26_sturm_root_count_word_v1",
        ("26C10",),
    ),
    "msc34_bvp_green_family": (
        "msc34_bvp_green_v1",
        "msc34_bvp_green_word_v1",
        ("34B05",),
    ),
    "msc35_wave_dalembert_family": (
        "msc35_wave_dalembert_v1",
        "msc35_wave_dalembert_word_v1",
        ("35L15",),
    ),
    "msc51_circle_geometry_family": (
        "msc51_circle_geometry_v1",
        "msc51_circle_geometry_word_v1",
        ("51N20",),
    ),
    "msc60_gambler_ruin_family": (
        "msc60_gambler_ruin_v1",
        "msc60_gambler_ruin_word_v1",
        ("60G40",),
    ),
    "msc62_distribution_contingency_family": (
        "msc62_distribution_contingency_v1",
        "msc62_distribution_contingency_word_v1",
        ("62E10",),
    ),
    "msc65_quadrature_error_family": (
        "msc65_quadrature_error_v1",
        "msc65_quadrature_error_word_v1",
        ("65D30",),
    ),
    "msc65_iterative_linear_solver_family": (
        "msc65_iterative_linear_solver_v1",
        "msc65_iterative_linear_solver_word_v1",
        ("65F10",),
    ),
    "msc90_network_flow_family": (
        "msc90_network_flow_v1",
        "msc90_network_flow_word_v1",
        ("90B10",),
    ),
}


def _all_generator_ids() -> Iterable[str]:
    for symbolic, word, _ in DEPTH2_FAMILIES.values():
        yield symbolic
        yield word


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch2_l3_contract_and_rlvr(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2027, seed_scope, difficulty)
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

    generated = GeneratedProblem(
        problem=problem,
        generator_id=generator_id,
        verifier_id=generator.verifier_id,
        seed=seed,
        structure_hash=make_structure_hash(
            problem.structure_family or generator_id,
            problem.structure_key,
        ),
    )
    row = build_dataset_record(generated, result, split="train")
    assert verify_answer(row.to_dict(), row.final_answer, steps=row.solution_steps)
    details = verify_answer_details(
        row.to_dict(),
        row.final_answer,
        steps=row.solution_steps,
    )
    assert details["verification_level"] == "L3_STEPS_SYMBOLIC"


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_depth_batch2_every_intermediate_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(78, seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,data", tuple(DEPTH2_FAMILIES.items()))
def test_depth_batch2_framing_parity_and_split(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
    for index in range(3):
        seed = derive_seed(18, family, index)
        first = symbolic.generate(rng_for(seed), 5)
        second = word.generate(rng_for(seed), 5)
        assert first.problem_spec == second.problem_spec
        assert first.spec_hash == second.spec_hash
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem
        structure_hash = make_structure_hash(family, first.structure_key)
        assert structure_hash == make_structure_hash(family, second.structure_key)
        assert assigner.split_for(structure_hash) == assigner.split_for(
            make_structure_hash(family, second.structure_key)
        )


@pytest.mark.parametrize("family,data", tuple(DEPTH2_FAMILIES.items()))
def test_depth_batch2_subbranch_codes(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    generator = create_generator(data[0])
    problem = generator.generate(rng_for(derive_seed(6, family, 0)), 3)
    assert set(problem.msc_codes) == set(data[2])


@pytest.mark.parametrize(
    "generator_id",
    tuple(data[0] for data in DEPTH2_FAMILIES.values()),
)
def test_depth_batch2_high_difficulty_structure_capacity(generator_id: str) -> None:
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(913, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))


def test_depth_batch2_registry_counts() -> None:
    registered = set(generator_ids())
    assert len(registered) == 350
    assert set(_all_generator_ids()).issubset(registered)
    assert len({create_generator(gid).structure_family for gid in registered}) == 171
