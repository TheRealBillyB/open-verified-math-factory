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

DEPTH3_FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "msc03_finite_model_family": (
        "msc03_finite_model_v1",
        "msc03_finite_model_word_v1",
        ("03C13",),
    ),
    "msc06_finite_lattice_family": (
        "msc06_finite_lattice_v1",
        "msc06_finite_lattice_word_v1",
        ("06B05",),
    ),
    "msc11_smith_normal_form_family": (
        "msc11_smith_normal_form_v1",
        "msc11_smith_normal_form_word_v1",
        ("11C20",),
    ),
    "msc11_elliptic_curve_family": (
        "msc11_elliptic_curve_v1",
        "msc11_elliptic_curve_word_v1",
        ("11G05",),
    ),
    "msc12_field_extension_family": (
        "msc12_field_extension_v1",
        "msc12_field_extension_word_v1",
        ("12F10",),
    ),
    "msc14_curve_intersection_family": (
        "msc14_curve_intersection_v1",
        "msc14_curve_intersection_word_v1",
        ("14Q05",),
    ),
    "msc20_character_theory_family": (
        "msc20_character_theory_v1",
        "msc20_character_theory_word_v1",
        ("20C15",),
    ),
    "msc30_mobius_transform_family": (
        "msc30_mobius_transform_v1",
        "msc30_mobius_transform_word_v1",
        ("30C15",),
    ),
    "msc34_planar_ode_family": (
        "msc34_planar_ode_v1",
        "msc34_planar_ode_word_v1",
        ("34C05",),
    ),
    "msc35_elliptic_pde_family": (
        "msc35_elliptic_pde_v1",
        "msc35_elliptic_pde_word_v1",
        ("35J05",),
    ),
    "msc42_haar_wavelet_family": (
        "msc42_haar_wavelet_v1",
        "msc42_haar_wavelet_word_v1",
        ("42C05",),
    ),
    "msc52_lattice_polytope_family": (
        "msc52_lattice_polytope_v1",
        "msc52_lattice_polytope_word_v1",
        ("52B20",),
    ),
    "msc53_riemannian_metric_family": (
        "msc53_riemannian_metric_v1",
        "msc53_riemannian_metric_word_v1",
        ("53C20",),
    ),
    "msc62_multivariate_stats_family": (
        "msc62_multivariate_stats_v1",
        "msc62_multivariate_stats_word_v1",
        ("62H20",),
    ),
    "msc65_numerical_ode_family": (
        "msc65_numerical_ode_v1",
        "msc65_numerical_ode_word_v1",
        ("65L05",),
    ),
}


def _all_generator_ids() -> Iterable[str]:
    for symbolic, word, _ in DEPTH3_FAMILIES.values():
        yield symbolic
        yield word


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch3_l3_contract_and_rlvr(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2028, seed_scope, difficulty)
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
def test_depth_batch3_every_intermediate_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(79, seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,data", tuple(DEPTH3_FAMILIES.items()))
def test_depth_batch3_framing_parity_and_split(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
    for index in range(3):
        seed = derive_seed(19, family, index)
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


@pytest.mark.parametrize("family,data", tuple(DEPTH3_FAMILIES.items()))
def test_depth_batch3_subbranch_codes(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    generator = create_generator(data[0])
    problem = generator.generate(rng_for(derive_seed(7, family, 0)), 3)
    assert set(problem.msc_codes) == set(data[2])


@pytest.mark.parametrize(
    "generator_id",
    tuple(data[0] for data in DEPTH3_FAMILIES.values()),
)
def test_depth_batch3_high_difficulty_structure_capacity(generator_id: str) -> None:
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(1014, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))


def test_depth_batch3_registry_counts() -> None:
    registered = set(generator_ids())
    assert len(registered) == 290
    assert set(_all_generator_ids()).issubset(registered)
    assert len({create_generator(gid).structure_family for gid in registered}) == 141


def test_lattice_prompts_do_not_reveal_construction_type() -> None:
    forbidden = ("n5", "m3", "boolean", "chain")
    for generator_id in (
        "msc06_finite_lattice_v1",
        "msc06_finite_lattice_word_v1",
    ):
        generator = create_generator(generator_id)
        for difficulty in range(1, 11):
            for index in range(12):
                problem = generator.generate(
                    rng_for(derive_seed(117, generator.seed_scope, index)),
                    difficulty,
                )
                lowered = problem.problem.lower()
                assert all(term not in lowered for term in forbidden)


def test_planar_prompts_do_not_reveal_mode_and_nodes_are_coupled() -> None:
    for generator_id in ("msc34_planar_ode_v1", "msc34_planar_ode_word_v1"):
        generator = create_generator(generator_id)
        for difficulty in range(1, 11):
            for index in range(12):
                problem = generator.generate(
                    rng_for(derive_seed(118, generator.seed_scope, index)),
                    difficulty,
                )
                assert "construction mode" not in problem.problem
                assert "mode is" not in problem.problem
        for index in range(24):
            problem = generator.generate(
                rng_for(derive_seed(119, generator.seed_scope, index)),
                10,
            )
            if problem.problem_spec["inputs"]["mode"] == "node":
                values = problem.problem_spec["inputs"]
                assert values["b"] != "0"
                assert values["c"] != "0"


def test_conic_conic_prompt_has_no_instance_specific_degree_spoiler() -> None:
    for generator_id in (
        "msc14_curve_intersection_v1",
        "msc14_curve_intersection_word_v1",
    ):
        generator = create_generator(generator_id)
        checked = 0
        for index in range(40):
            problem = generator.generate(
                rng_for(derive_seed(120, generator.seed_scope, index)),
                5,
            )
            if problem.problem_spec["inputs"]["mode"] != "conic_conic":
                continue
            checked += 1
            assert "exactly two affine" not in problem.problem
            assert "namely 2" not in problem.problem
            assert "[0:1:0]" not in problem.problem
            assert "sum_affine_multiplicities" in problem.problem
            assert "remaining_degree" in problem.problem
        assert checked > 0


def test_metric_and_polytope_prompts_use_prose_instead_of_raw_json() -> None:
    for generator_id in (
        "msc52_lattice_polytope_v1",
        "msc52_lattice_polytope_word_v1",
        "msc53_riemannian_metric_v1",
        "msc53_riemannian_metric_word_v1",
    ):
        generator = create_generator(generator_id)
        for index in range(40):
            problem = generator.generate(
                rng_for(derive_seed(121, generator.seed_scope, index)),
                10,
            )
            assert '"mode":' not in problem.problem
            assert "f_terms" not in problem.problem
            assert "E_terms" not in problem.problem
            assert "G_terms" not in problem.problem
