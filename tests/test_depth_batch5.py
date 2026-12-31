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

DEPTH5_FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "msc03_automata_language_family": (
        "msc03_automata_language_v1",
        "msc03_automata_language_word_v1",
        ("03D05",),
    ),
    "msc06_heyting_lattice_family": (
        "msc06_heyting_lattice_v1",
        "msc06_heyting_lattice_word_v1",
        ("06D20",),
    ),
    "msc11_modular_form_family": (
        "msc11_modular_form_v1",
        "msc11_modular_form_word_v1",
        ("11F11",),
    ),
    "msc11_continued_fraction_family": (
        "msc11_continued_fraction_v1",
        "msc11_continued_fraction_word_v1",
        ("11J70",),
    ),
    "msc14_monomial_ideal_family": (
        "msc14_monomial_ideal_v1",
        "msc14_monomial_ideal_word_v1",
        ("14M25",),
    ),
    "msc18_finite_category_family": (
        "msc18_finite_category_v1",
        "msc18_finite_category_word_v1",
        ("18A30",),
    ),
    "msc20_linear_group_family": (
        "msc20_linear_group_v1",
        "msc20_linear_group_word_v1",
        ("20G40",),
    ),
    "msc26_analytic_inequality_family": (
        "msc26_analytic_inequality_v1",
        "msc26_analytic_inequality_word_v1",
        ("26D15",),
    ),
    "msc34_lyapunov_stability_family": (
        "msc34_lyapunov_stability_v1",
        "msc34_lyapunov_stability_word_v1",
        ("34D20",),
    ),
    "msc35_transport_pde_family": (
        "msc35_transport_pde_v1",
        "msc35_transport_pde_word_v1",
        ("35F10",),
    ),
    "msc37_interval_map_family": (
        "msc37_interval_map_v1",
        "msc37_interval_map_word_v1",
        ("37E05",),
    ),
    "msc51_reflection_isometry_family": (
        "msc51_reflection_isometry_v1",
        "msc51_reflection_isometry_word_v1",
        ("51F15",),
    ),
    "msc60_queueing_model_family": (
        "msc60_queueing_model_v1",
        "msc60_queueing_model_word_v1",
        ("60K25",),
    ),
    "msc65_ftcs_heat_family": (
        "msc65_ftcs_heat_v1",
        "msc65_ftcs_heat_word_v1",
        ("65M06",),
    ),
    "msc68_combinatorial_algorithm_family": (
        "msc68_combinatorial_algorithm_v1",
        "msc68_combinatorial_algorithm_word_v1",
        ("68W40",),
    ),
}


def _all_generator_ids() -> Iterable[str]:
    for symbolic, word, _ in DEPTH5_FAMILIES.values():
        yield symbolic
        yield word


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch5_l3_contract_and_rlvr(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2030, seed_scope, difficulty)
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
def test_depth_batch5_every_intermediate_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(83, seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,data", tuple(DEPTH5_FAMILIES.items()))
def test_depth_batch5_framing_parity_and_split(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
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
        structure_hash = make_structure_hash(family, first.structure_key)
        assert structure_hash == make_structure_hash(family, second.structure_key)
        assert assigner.split_for(structure_hash) == assigner.split_for(
            make_structure_hash(family, second.structure_key)
        )


@pytest.mark.parametrize("family,data", tuple(DEPTH5_FAMILIES.items()))
def test_depth_batch5_subbranch_codes(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    generator = create_generator(data[0])
    problem = generator.generate(rng_for(derive_seed(9, family, 0)), 3)
    assert set(problem.msc_codes) == set(data[2])


@pytest.mark.parametrize(
    "generator_id",
    tuple(data[0] for data in DEPTH5_FAMILIES.values()),
)
def test_depth_batch5_high_difficulty_structure_capacity(generator_id: str) -> None:
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(1016, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_depth_batch5_prompts_avoid_raw_json_and_mode_spoilers(
    generator_id: str,
) -> None:
    generator = create_generator(generator_id)
    for difficulty in (1, 5, 10):
        for index in range(10):
            problem = generator.generate(
                rng_for(derive_seed(84, generator.seed_scope, index)),
                difficulty,
            )
            assert '"mode":' not in problem.problem
            assert "construction mode" not in problem.problem
            assert "mode is" not in problem.problem


def test_depth_batch5_registry_counts() -> None:
    registered = set(generator_ids())
    assert len(registered) == 350
    assert set(_all_generator_ids()).issubset(registered)
    assert len({create_generator(gid).structure_family for gid in registered}) == 171
    assert len({code[:3] for gid in registered for code in create_generator(gid).msc_codes}) == 150


def _rational_strings(value: object) -> Iterable[str]:
    if isinstance(value, str) and re.fullmatch(r"-?\d+(?:/\d+)?", value):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _rational_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _rational_strings(item)


def test_interval_map_difficulty10_rationals_are_compact() -> None:
    for generator_id in ("msc37_interval_map_v1", "msc37_interval_map_word_v1"):
        generator = create_generator(generator_id)
        for index in range(100):
            problem = generator.generate(
                rng_for(derive_seed(122, generator.seed_scope, index)),
                10,
            )
            assert problem.problem_spec["inputs"]["steps"] <= 10
            if problem.problem_spec["inputs"]["map_type"] == "quadratic":
                assert problem.problem_spec["inputs"]["steps"] <= 4
            answer = json.loads(problem.final_answer)
            assert max(map(len, _rational_strings(answer)), default=0) <= 60
            for step in problem.solution_steps:
                assert max(map(len, _rational_strings(json.loads(step))), default=0) <= 60


def test_finite_category_answers_and_steps_are_compact() -> None:
    for generator_id in (
        "msc18_finite_category_v1",
        "msc18_finite_category_word_v1",
    ):
        generator = create_generator(generator_id)
        for index in range(30):
            problem = generator.generate(
                rng_for(derive_seed(123, generator.seed_scope, index)),
                10,
            )
            queries = problem.problem_spec["inputs"]["composition_queries"]
            assert 6 <= len(queries) <= 12
            answer = json.loads(problem.final_answer)
            assert len(answer["compositions"]) == len(queries)
            assert len(problem.final_answer) <= 4096
            assert sum(len(step) for step in problem.solution_steps) <= 4096


def test_reflection_and_monomial_prompt_wording() -> None:
    reflection = create_generator("msc51_reflection_isometry_word_v1")
    reflection_problem = reflection.generate(
        rng_for(derive_seed(124, reflection.seed_scope, 0)),
        5,
    )
    assert "normal vector" in reflection_problem.problem
    assert "unit-normal direction" not in reflection_problem.problem

    monomial = create_generator("msc14_monomial_ideal_word_v1")
    monomial_problem = monomial.generate(
        rng_for(derive_seed(125, monomial.seed_scope, 0)),
        5,
    )
    assert "Write x^a" in monomial_problem.problem
    assert "write x^a" not in monomial_problem.problem
