from __future__ import annotations

import json
import re
from collections.abc import Iterable

import pytest

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory_rlvr import verify_answer, verify_answer_details

DEPTH4_FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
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
    "msc11_binary_quadratic_form_family": (
        "msc11_binary_quadratic_form_v1",
        "msc11_binary_quadratic_form_word_v1",
        ("11E12",),
    ),
    "msc11_quadratic_integer_ring_family": (
        "msc11_quadratic_integer_ring_v1",
        "msc11_quadratic_integer_ring_word_v1",
        ("11R11",),
    ),
    "msc13_gaussian_integer_family": (
        "msc13_gaussian_integer_v1",
        "msc13_gaussian_integer_word_v1",
        ("13F05",),
    ),
    "msc16_group_algebra_family": (
        "msc16_group_algebra_v1",
        "msc16_group_algebra_word_v1",
        ("16S34",),
    ),
    "msc20_free_group_word_family": (
        "msc20_free_group_v1",
        "msc20_free_group_word_v1",
        ("20F05",),
    ),
    "msc30_complex_power_series_family": (
        "msc30_complex_power_series_v1",
        "msc30_complex_power_series_word_v1",
        ("30B10",),
    ),
    "msc33_gamma_beta_family": (
        "msc33_gamma_beta_v1",
        "msc33_gamma_beta_word_v1",
        ("33B15",),
    ),
    "msc46_normed_space_family": (
        "msc46_normed_space_v1",
        "msc46_normed_space_word_v1",
        ("46B20",),
    ),
    "msc60_concentration_bound_family": (
        "msc60_concentration_bound_v1",
        "msc60_concentration_bound_word_v1",
        ("60F10",),
    ),
    "msc62_bayes_decision_family": (
        "msc62_bayes_decision_v1",
        "msc62_bayes_decision_word_v1",
        ("62C10",),
    ),
    "msc68_string_algorithm_family": (
        "msc68_string_algorithm_v1",
        "msc68_string_algorithm_word_v1",
        ("68R15",),
    ),
    "msc91_voting_theory_family": (
        "msc91_voting_theory_v1",
        "msc91_voting_theory_word_v1",
        ("91B12",),
    ),
    "msc93_discrete_control_family": (
        "msc93_discrete_control_v1",
        "msc93_discrete_control_word_v1",
        ("93C55",),
    ),
}


def _all_generator_ids() -> Iterable[str]:
    for symbolic, word, _ in DEPTH4_FAMILIES.values():
        yield symbolic
        yield word


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch4_l3_contract_and_rlvr(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2029, seed_scope, difficulty)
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
def test_depth_batch4_every_intermediate_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(81, seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,data", tuple(DEPTH4_FAMILIES.items()))
def test_depth_batch4_framing_parity_and_split(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
    for index in range(3):
        seed = derive_seed(21, family, index)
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


@pytest.mark.parametrize("family,data", tuple(DEPTH4_FAMILIES.items()))
def test_depth_batch4_subbranch_codes(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    generator = create_generator(data[0])
    problem = generator.generate(rng_for(derive_seed(8, family, 0)), 3)
    assert set(problem.msc_codes) == set(data[2])


@pytest.mark.parametrize(
    "generator_id",
    tuple(data[0] for data in DEPTH4_FAMILIES.values()),
)
def test_depth_batch4_high_difficulty_structure_capacity(generator_id: str) -> None:
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(1015, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_depth_batch4_prompts_avoid_raw_json_and_mode_spoilers(
    generator_id: str,
) -> None:
    generator = create_generator(generator_id)
    for difficulty in (1, 5, 10):
        for index in range(10):
            problem = generator.generate(
                rng_for(derive_seed(82, generator.seed_scope, index)),
                difficulty,
            )
            assert '"mode":' not in problem.problem
            assert "construction mode" not in problem.problem
            assert "mode is" not in problem.problem


def test_depth_batch4_registry_counts() -> None:
    registered = set(generator_ids())
    assert len(registered) == 320
    assert set(_all_generator_ids()).issubset(registered)
    assert len({create_generator(gid).structure_family for gid in registered}) == 156
    assert len({code[:3] for gid in registered for code in create_generator(gid).msc_codes}) == 135


def test_concentration_word_prompt_interpolates_deviation() -> None:
    generator = create_generator("msc60_concentration_bound_word_v1")
    problem = generator.generate(rng_for(derive_seed(41, generator.seed_scope, 0)), 1)
    deviation = problem.problem_spec["inputs"]["k"]
    assert f"at least {deviation} from the batch mean" in problem.problem
    assert "{deviation}" not in problem.problem


def test_normed_space_prompts_use_nested_matrix_lists() -> None:
    for generator_id in ("msc46_normed_space_v1", "msc46_normed_space_word_v1"):
        generator = create_generator(generator_id)
        problem = generator.generate(rng_for(derive_seed(42, generator.seed_scope, 0)), 5)
        matrix = problem.problem_spec["inputs"]["A"]
        assert "\\begin{pmatrix}" not in problem.problem
        assert f"{json.dumps(matrix, separators=(',', ':'))}" in problem.problem


def test_power_series_prompts_state_complex_encoding_and_d_k() -> None:
    for generator_id in (
        "msc30_complex_power_series_v1",
        "msc30_complex_power_series_word_v1",
    ):
        generator = create_generator(generator_id)
        for index in range(20):
            problem = generator.generate(
                rng_for(derive_seed(43, generator.seed_scope, index)),
                1,
            )
            assert "1 coefficients" not in problem.problem
            assert "[real, imag]" in problem.problem
            assert '["34", "-78"]' in problem.problem
            assert "c_k = sum_{i+j=k}" not in problem.problem
            assert "d_k = sum_{i+j=k}" in problem.problem


def test_all_registered_prompts_have_no_unformatted_placeholders() -> None:
    placeholder = re.compile(r"(?<![\\A-Za-z])\{([a-z_][a-z0-9_]{2,})\}")
    for generator_id in generator_ids():
        generator = create_generator(generator_id)
        for difficulty in (1, 5, 10):
            for index in range(2):
                problem = generator.generate(
                    rng_for(derive_seed(91, generator.seed_scope, index)),
                    difficulty,
                )
                match = placeholder.search(problem.problem)
                assert match is None, (
                    generator_id,
                    difficulty,
                    index,
                    match.group(0),
                    problem.problem,
                )
