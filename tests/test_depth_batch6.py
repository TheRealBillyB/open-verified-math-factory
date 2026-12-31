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

DEPTH6_FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "msc11_modular_exponent_family": (
        "msc11_modular_exponent_v1",
        "msc11_modular_exponent_word_v1",
        ("11Y11",),
    ),
    "msc13_polynomial_interpolation_family": (
        "msc13_polynomial_interpolation_v1",
        "msc13_polynomial_interpolation_word_v1",
        ("13B25",),
    ),
    "msc16_cyclic_module_family": (
        "msc16_cyclic_module_v1",
        "msc16_cyclic_module_word_v1",
        ("16D25",),
    ),
    "msc20_affine_group_family": (
        "msc20_affine_group_v1",
        "msc20_affine_group_word_v1",
        ("20E22",),
    ),
    "msc26_taylor_hessian_family": (
        "msc26_taylor_hessian_v1",
        "msc26_taylor_hessian_word_v1",
        ("26E05",),
    ),
    "msc28_measure_preserving_family": (
        "msc28_measure_preserving_v1",
        "msc28_measure_preserving_word_v1",
        ("28D05",),
    ),
    "msc34_delay_equation_family": (
        "msc34_delay_equation_v1",
        "msc34_delay_equation_word_v1",
        ("34K06",),
    ),
    "msc40_cesaro_mean_family": (
        "msc40_cesaro_mean_v1",
        "msc40_cesaro_mean_word_v1",
        ("40C05",),
    ),
    "msc42_fourier_series_2d_family": (
        "msc42_fourier_series_2d_v1",
        "msc42_fourier_series_2d_word_v1",
        ("42B05",),
    ),
    "msc47_linear_operator_family": (
        "msc47_linear_operator_v1",
        "msc47_linear_operator_word_v1",
        ("47B15",),
    ),
    "msc51_projective_plane_family": (
        "msc51_projective_plane_v1",
        "msc51_projective_plane_word_v1",
        ("51A20",),
    ),
    "msc54_finite_metric_family": (
        "msc54_finite_metric_v1",
        "msc54_finite_metric_word_v1",
        ("54E35",),
    ),
    "msc65_elliptic_fd_family": (
        "msc65_elliptic_fd_v1",
        "msc65_elliptic_fd_word_v1",
        ("65N06",),
    ),
    "msc70_hamiltonian_poisson_family": (
        "msc70_hamiltonian_poisson_v1",
        "msc70_hamiltonian_poisson_word_v1",
        ("70H05",),
    ),
    "msc81_quantum_perturbation_family": (
        "msc81_quantum_perturbation_v1",
        "msc81_quantum_perturbation_word_v1",
        ("81Q15",),
    ),
}


def _all_generator_ids() -> Iterable[str]:
    for symbolic, word, _ in DEPTH6_FAMILIES.values():
        yield symbolic
        yield word


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_depth_batch6_l3_contract_and_rlvr(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2031, seed_scope, difficulty)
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
def test_depth_batch6_every_intermediate_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(85, seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,data", tuple(DEPTH6_FAMILIES.items()))
def test_depth_batch6_framing_parity_and_split(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
    for index in range(3):
        seed = derive_seed(23, family, index)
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


@pytest.mark.parametrize("family,data", tuple(DEPTH6_FAMILIES.items()))
def test_depth_batch6_subbranch_codes(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    generator = create_generator(data[0])
    problem = generator.generate(rng_for(derive_seed(10, family, 0)), 3)
    assert set(problem.msc_codes) == set(data[2])


@pytest.mark.parametrize(
    "generator_id",
    tuple(data[0] for data in DEPTH6_FAMILIES.values()),
)
def test_depth_batch6_high_difficulty_structure_capacity(generator_id: str) -> None:
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(1017, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_depth_batch6_prompts_avoid_raw_json_and_mode_spoilers(
    generator_id: str,
) -> None:
    generator = create_generator(generator_id)
    for difficulty in (1, 5, 10):
        for index in range(10):
            problem = generator.generate(
                rng_for(derive_seed(86, generator.seed_scope, index)),
                difficulty,
            )
            assert '"mode":' not in problem.problem
            assert "construction mode" not in problem.problem
            assert "mode is" not in problem.problem


def test_depth_batch6_registry_counts() -> None:
    registered = set(generator_ids())
    assert len(registered) == 350
    assert set(_all_generator_ids()).issubset(registered)
    assert len({create_generator(gid).structure_family for gid in registered}) == 171
    assert len({code[:3] for gid in registered for code in create_generator(gid).msc_codes}) == 150


def test_measure_preserving_orbits_have_difficulty_scaled_length() -> None:
    for generator_id in (
        "msc28_measure_preserving_v1",
        "msc28_measure_preserving_word_v1",
    ):
        generator = create_generator(generator_id)
        for difficulty in range(1, 11):
            for index in range(20):
                problem = generator.generate(
                    rng_for(derive_seed(126, generator.seed_scope, index)),
                    difficulty,
                )
                steps = problem.problem_spec["inputs"]["orbit_steps"]
                assert steps >= max(2, difficulty // 2)
                answer = json.loads(problem.final_answer)
                assert len(answer["orbit"]) == steps + 1


def test_elliptic_fd_word_uses_grammatical_article() -> None:
    generator = create_generator("msc65_elliptic_fd_word_v1")
    problem = generator.generate(rng_for(derive_seed(127, generator.seed_scope, 0)), 7)
    assert "a 5 by 5 lattice" in problem.problem
    assert "an 5 by 5 lattice" not in problem.problem
