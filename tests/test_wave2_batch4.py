from __future__ import annotations

import json
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import pytest

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, RawProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory_rlvr import verify_answer, verify_answer_details

BATCH4_FAMILIES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "msc19_free_resolution_k0_family": (
        "msc19_free_resolution_k0_v1",
        "msc19_free_resolution_k0_word_v1",
        ("19",),
    ),
    "msc22_heisenberg_group_family": (
        "msc22_heisenberg_group_v1",
        "msc22_heisenberg_group_word_v1",
        ("22",),
    ),
    "msc31_harmonic_polynomial_family": (
        "msc31_harmonic_polynomial_v1",
        "msc31_harmonic_polynomial_word_v1",
        ("31",),
    ),
    "msc32_wirtinger_levi_family": (
        "msc32_wirtinger_levi_v1",
        "msc32_wirtinger_levi_word_v1",
        ("32",),
    ),
    "msc41_pade_approximation_family": (
        "msc41_pade_approximation_v1",
        "msc41_pade_approximation_word_v1",
        ("41",),
    ),
    "msc43_cyclic_harmonic_family": (
        "msc43_cyclic_harmonic_v1",
        "msc43_cyclic_harmonic_word_v1",
        ("43",),
    ),
    "msc57_surface_classification_family": (
        "msc57_surface_classification_v1",
        "msc57_surface_classification_word_v1",
        ("57",),
    ),
    "msc58_exterior_forms_family": (
        "msc58_exterior_forms_v1",
        "msc58_exterior_forms_word_v1",
        ("58",),
    ),
    "msc82_boltzmann_ising_family": (
        "msc82_boltzmann_ising_v1",
        "msc82_boltzmann_ising_word_v1",
        ("82",),
    ),
    "msc85_kepler_orbit_family": (
        "msc85_kepler_orbit_v1",
        "msc85_kepler_orbit_word_v1",
        ("85",),
    ),
    "msc86_seismic_ray_family": (
        "msc86_seismic_ray_v1",
        "msc86_seismic_ray_word_v1",
        ("86",),
    ),
    "msc22_58_lie_group_forms_family": (
        "msc22_58_lie_group_forms_v1",
        "msc22_58_lie_group_forms_word_v1",
        ("22", "58"),
    ),
    "msc31_32_pluriharmonic_polynomial_family": (
        "msc31_32_pluriharmonic_polynomial_v1",
        "msc31_32_pluriharmonic_polynomial_word_v1",
        ("31", "32"),
    ),
    "msc41_65_85_kepler_pade_newton_family": (
        "msc41_65_85_kepler_pade_newton_v1",
        "msc41_65_85_kepler_pade_newton_word_v1",
        ("41", "65", "85"),
    ),
}


def _all_generator_ids() -> Iterable[str]:
    for symbolic, word, _ in BATCH4_FAMILIES.values():
        yield symbolic
        yield word


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_wave2_batch4_l3_contract_and_rlvr(
    generator_id: str,
    difficulty: int,
) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2026, seed_scope, difficulty)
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
    assert verify_answer(
        row.to_dict(),
        row.final_answer,
        steps=row.solution_steps,
    )
    details = verify_answer_details(
        row.to_dict(),
        row.final_answer,
        steps=row.solution_steps,
    )
    assert details["verification_level"] == "L3_STEPS_SYMBOLIC"


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_wave2_batch4_every_intermediate_step_is_checked(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(77, seed_scope, 0)), 7)
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(
            problem,
            problem.final_answer,
            corrupted,
        ).passed


@pytest.mark.parametrize("family,data", tuple(BATCH4_FAMILIES.items()))
def test_wave2_batch4_framing_parity_and_split(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    symbolic = create_generator(data[0])
    word = create_generator(data[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
    for index in range(3):
        seed = derive_seed(17, family, index)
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


@pytest.mark.parametrize("family,data", tuple(BATCH4_FAMILIES.items()))
def test_wave2_batch4_cross_branch_codes(
    family: str,
    data: tuple[str, str, tuple[str, ...]],
) -> None:
    generator = create_generator(data[0])
    problem = generator.generate(rng_for(derive_seed(5, family, 0)), 3)
    assert {code[:2] for code in problem.msc_codes} == set(data[2])


@pytest.mark.parametrize(
    "generator_id",
    tuple(data[0] for data in BATCH4_FAMILIES.values()),
)
def test_wave2_batch4_high_difficulty_structure_capacity(generator_id: str) -> None:
    generator = create_generator(generator_id)
    keys = {
        generator.generate(
            rng_for(derive_seed(812, generator.seed_scope, index)),
            10,
        ).structure_key
        for index in range(150)
    }
    assert len(keys) >= 120, (generator_id, len(keys))


def test_wave2_batch4_inverse_missing_entries_render_json_null() -> None:
    linear = create_generator("msc15_linear_system_inverse_v1")
    linear_problem = linear.generate(rng_for(derive_seed(1, "null", 0)), 5)
    assert "None" not in linear_problem.problem
    assert "null" in linear_problem.problem

    conduction = create_generator("msc80_composite_conduction_inverse_v1")
    conduction_problem = conduction.generate(
        rng_for(derive_seed(2, "null", 0)),
        5,
    )
    assert "None" not in conduction_problem.problem
    assert "null" in conduction_problem.problem


def test_seismic_vertical_travel_time_at_zero_ray_parameter() -> None:
    verifier = create_verifier("msc86_seismic_ray_verifier_v1")
    spec = {
        "spec_version": 1,
        "task_type": "seismic_ray",
        "inputs": {
            "ray_parameter": "0",
            "layers": [["1", "2"], ["3", "4"]],
        },
    }
    problem = RawProblem(
        problem="Vertical seismic travel time.",
        final_answer="placeholder",
        answer_format="json",
        msc_codes=("86A20",),
        msc_primary="86",
        branch_name="geophysics",
        difficulty=1,
        problem_spec=spec,
    )
    answer = json.dumps(
        {
            "ray_parameter": "0",
            "vertical_slownesses": ["1/2", "1/4"],
            "horizontal_distance": "0",
            "travel_time": "5/4",
        }
    )
    result = verifier.verify(problem, answer)
    assert result.passed, result.errors


def test_seismic_word_prompt_uses_squared_velocity() -> None:
    for generator_id in ("msc86_seismic_ray_v1", "msc86_seismic_ray_word_v1"):
        generator = create_generator(generator_id)
        problem = generator.generate(rng_for(derive_seed(5, generator.seed_scope, 0)), 4)
        assert "v_i^2" in problem.problem
        assert "h_i/(v_i^2*q_i)" in problem.problem


def test_kepler_period_ratios_include_gravitational_parameters() -> None:
    generator = create_generator("msc85_kepler_orbit_v1")
    problem = generator.generate(rng_for(derive_seed(7, "kepler-mu", 0)), 5)
    answer = json.loads(problem.final_answer)
    mus = [Fraction(value) for value in problem.problem_spec["inputs"]["gravitational_parameters"]]
    axes = [Fraction(orbit["semi_major_axis"]) for orbit in answer["orbits"]]
    ratios = [Fraction(value) for value in answer["period_ratios_squared"]]
    for index, ratio in enumerate(ratios):
        expected = (axes[index] / axes[0]) ** 3 * (mus[0] / mus[index])
        assert ratio == expected
        assert ratio * mus[index] / axes[index] ** 3 == mus[0] / axes[0] ** 3


def test_k_theory_presentation_matrix_has_target_by_source_shape() -> None:
    generator = create_generator("msc19_free_resolution_k0_v1")
    problem = generator.generate(rng_for(derive_seed(8, "k-shape", 0)), 5)
    matrix = problem.problem_spec["inputs"]["matrix"]
    answer = json.loads(problem.final_answer)
    assert len(matrix) > len(matrix[0])
    assert answer["rank"] == len(matrix[0])
    assert answer["k0_class"] == len(matrix) - len(matrix[0])


def test_exterior_forms_wedge_degree_does_not_overflow_dimension() -> None:
    generator = create_generator("msc58_exterior_forms_v1")
    for difficulty in (1, 5, 10):
        problem = generator.generate(
            rng_for(derive_seed(9, "form-degree", difficulty)),
            difficulty,
        )
        inputs = problem.problem_spec["inputs"]
        dimension = len(inputs["alpha"][0][1])
        alpha_degree = max(len(term[2]) for term in inputs["alpha"])
        beta_degree = max(len(term[2]) for term in inputs["beta"])
        assert alpha_degree + beta_degree <= dimension


def test_surface_word_prompt_uses_orientation_words() -> None:
    generator = create_generator("msc57_surface_classification_word_v1")
    problem = generator.generate(rng_for(derive_seed(10, "surface-word", 0)), 5)
    assert "orientable=False" not in problem.problem
    assert "orientable=True" not in problem.problem
    assert "non-orientable" in problem.problem or "orientable" in problem.problem


def test_wave2_batch4_registry_and_msc_milestone() -> None:
    registered = set(generator_ids())
    assert len(registered) == 260
    assert set(_all_generator_ids()).issubset(registered)
    primaries = {create_generator(generator_id).msc_primary[:2] for generator_id in registered}
    expected = {
        "03",
        "05",
        "06",
        "08",
        "11",
        "12",
        "13",
        "14",
        "15",
        "16",
        "17",
        "18",
        "19",
        "20",
        "22",
        "26",
        "28",
        "30",
        "31",
        "32",
        "33",
        "34",
        "35",
        "37",
        "39",
        "40",
        "41",
        "42",
        "43",
        "44",
        "45",
        "46",
        "47",
        "49",
        "51",
        "52",
        "53",
        "54",
        "55",
        "57",
        "58",
        "60",
        "62",
        "65",
        "68",
        "70",
        "74",
        "76",
        "78",
        "80",
        "81",
        "82",
        "83",
        "85",
        "86",
        "90",
        "91",
        "92",
        "93",
        "94",
    }
    assert len(expected) == 60
    assert primaries == expected
    assert len({create_generator(gid).structure_family for gid in registered}) == 126


def test_wave2_batch4_verifiers_have_no_eval_or_sympify() -> None:
    verifier_dir = Path(__file__).resolve().parents[1] / "src" / "mathfactory" / "verifiers"
    for path in verifier_dir.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "eval(" not in text, path
        assert "sp.sympify(" not in text, path
