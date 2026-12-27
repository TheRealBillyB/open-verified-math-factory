from __future__ import annotations

import json
from collections.abc import Iterable

import pytest
import sympy as sp

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory_rlvr import verify_answer, verify_answer_details

WAVE1_BATCH3_FAMILIES: dict[str, tuple[str, str]] = {
    "msc12_finite_field_inverse_family": (
        "msc12_finite_field_inverse_v1",
        "msc12_finite_field_inverse_word_v1",
    ),
    "msc16_ring_idempotents_family": (
        "msc16_ring_idempotents_v1",
        "msc16_ring_idempotents_word_v1",
    ),
    "msc28_interval_union_measure_family": (
        "msc28_interval_union_measure_v1",
        "msc28_interval_union_measure_word_v1",
    ),
    "msc30_complex_residue_family": (
        "msc30_complex_residue_v1",
        "msc30_complex_residue_word_v1",
    ),
    "msc40_rational_series_sum_family": (
        "msc40_rational_series_sum_v1",
        "msc40_rational_series_sum_word_v1",
    ),
    "msc52_convex_hull_area_family": (
        "msc52_convex_hull_area_v1",
        "msc52_convex_hull_area_word_v1",
    ),
    "msc53_graph_gaussian_curvature_family": (
        "msc53_graph_gaussian_curvature_v1",
        "msc53_graph_gaussian_curvature_word_v1",
    ),
    "msc54_interval_topology_family": (
        "msc54_interval_topology_v1",
        "msc54_interval_topology_word_v1",
    ),
    "msc55_triangulated_surface_family": (
        "msc55_triangulated_surface_v1",
        "msc55_triangulated_surface_word_v1",
    ),
    "msc65_newton_iteration_family": (
        "msc65_newton_iteration_v1",
        "msc65_newton_iteration_word_v1",
    ),
    "msc28_60_step_density_probability_family": (
        "msc28_60_step_density_probability_v1",
        "msc28_60_step_density_probability_word_v1",
    ),
    "msc30_42_residue_trig_integral_family": (
        "msc30_42_residue_trig_integral_v1",
        "msc30_42_residue_trig_integral_word_v1",
    ),
    "msc53_55_gauss_bonnet_family": (
        "msc53_55_gauss_bonnet_v1",
        "msc53_55_gauss_bonnet_word_v1",
    ),
}

CROSS_BRANCH_FAMILIES = {
    "msc28_60_step_density_probability_family",
    "msc30_42_residue_trig_integral_family",
    "msc53_55_gauss_bonnet_family",
}


def _all_generator_ids() -> Iterable[str]:
    for pair in WAVE1_BATCH3_FAMILIES.values():
        yield from pair


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_batch3_generator_has_spec_and_family_contract(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None)
    assert seed_scope is not None
    assert generator.structure_family in WAVE1_BATCH3_FAMILIES
    seed = derive_seed(2026, seed_scope, 3)
    problem = generator.generate(rng_for(seed), 5)
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert generator._render(problem.problem_spec) == problem.problem


@pytest.mark.parametrize("family,generator_pair", tuple(WAVE1_BATCH3_FAMILIES.items()))
def test_batch3_framings_share_spec_structure_and_split(
    family: str,
    generator_pair: tuple[str, str],
) -> None:
    symbolic = create_generator(generator_pair[0])
    word = create_generator(generator_pair[1])
    assert symbolic.structure_family == family
    assert word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family

    assigner = SplitAssigner()
    for index in range(5):
        seed = derive_seed(17, family, index)
        first = symbolic.generate(rng_for(seed), 4)
        second = word.generate(rng_for(seed), 4)
        assert first.problem_spec == second.problem_spec
        assert first.spec_hash == second.spec_hash
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.solution_steps == second.solution_steps
        assert first.problem != second.problem
        first_hash = make_structure_hash(family, first.structure_key)
        second_hash = make_structure_hash(family, second.structure_key)
        assert first_hash == second_hash
        assert assigner.split_for(first_hash) == assigner.split_for(second_hash)


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_batch3_verification_and_rlvr_round_trip(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(99, seed_scope, 2)
    problem = generator.generate(rng_for(seed), 5)
    verification = verifier.verify(
        problem,
        problem.final_answer,
        problem.solution_steps,
    )
    assert verification.passed, verification.errors
    assert verification.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC

    mutant = _mutated_candidate(problem)
    assert not verifier.verify(problem, mutant).passed
    assert not verifier.verify(problem, problem.final_answer, ("bogus step",)).passed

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
    row = build_dataset_record(generated, verification, split="train")
    assert verify_answer(row.to_dict(), row.final_answer)
    assert verify_answer(row.to_dict(), row.final_answer, steps=row.solution_steps)
    details = verify_answer_details(
        row.to_dict(),
        row.final_answer,
        steps=row.solution_steps,
    )
    assert details["verification_level"] == "L2_ANSWER_SYMBOLIC"
    assert not verify_answer(row.to_dict(), row.final_answer, steps=("bogus step",))


@pytest.mark.parametrize("family", tuple(CROSS_BRANCH_FAMILIES))
def test_batch3_bridge_families_are_cross_branch(family: str) -> None:
    generator = create_generator(WAVE1_BATCH3_FAMILIES[family][0])
    seed = derive_seed(5, family, 0)
    problem = generator.generate(rng_for(seed), 3)
    assert len({code[:2] for code in problem.msc_codes}) >= 2


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_batch3_difficulty_changes_mathematical_depth(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    low = generator.generate(rng_for(derive_seed(31, seed_scope, 0)), 1)
    high = generator.generate(rng_for(derive_seed(31, seed_scope, 1)), 10)
    family = generator.structure_family

    if family == "msc12_finite_field_inverse_family":
        assert len(high.problem_spec["inputs"]["modulus"]) > len(
            low.problem_spec["inputs"]["modulus"]
        )
    elif family == "msc16_ring_idempotents_family":
        assert len(sp.factorint(high.problem_spec["inputs"]["modulus"])) > len(
            sp.factorint(low.problem_spec["inputs"]["modulus"])
        )
    elif family == "msc28_interval_union_measure_family":
        assert len(high.problem_spec["inputs"]["intervals"]) > len(
            low.problem_spec["inputs"]["intervals"]
        )
    elif family == "msc30_complex_residue_family":
        assert high.problem_spec["inputs"]["pole_order"] > low.problem_spec["inputs"]["pole_order"]
        assert len(high.problem_spec["inputs"]["numerator_coefficients"]) > len(
            low.problem_spec["inputs"]["numerator_coefficients"]
        )
    elif family == "msc40_rational_series_sum_family":
        assert len(high.problem_spec["inputs"]["weights"]) > len(
            low.problem_spec["inputs"]["weights"]
        )
    elif family == "msc52_convex_hull_area_family":
        assert len(high.problem_spec["inputs"]["points"]) > len(
            low.problem_spec["inputs"]["points"]
        )
    elif family == "msc53_graph_gaussian_curvature_family":
        x, y = sp.symbols("x y")
        low_degree = sp.Poly(sp.sympify(low.problem_spec["inputs"]["expression"]), x, y)
        high_degree = sp.Poly(sp.sympify(high.problem_spec["inputs"]["expression"]), x, y)
        assert high_degree.total_degree() > low_degree.total_degree()
    elif family == "msc54_interval_topology_family":
        assert len(high.problem_spec["inputs"]["intervals"]) > len(
            low.problem_spec["inputs"]["intervals"]
        )
    elif family == "msc55_triangulated_surface_family":
        assert json.loads(high.final_answer)["genus"] > json.loads(low.final_answer)["genus"]
    elif family == "msc65_newton_iteration_family":
        assert high.problem_spec["inputs"]["power"] > low.problem_spec["inputs"]["power"]
        assert high.problem_spec["inputs"]["iterations"] > low.problem_spec["inputs"]["iterations"]
    elif family == "msc28_60_step_density_probability_family":
        assert len(high.problem_spec["inputs"]["weights"]) > len(
            low.problem_spec["inputs"]["weights"]
        )
        assert len(high.problem_spec["inputs"]["events"]) > len(
            low.problem_spec["inputs"]["events"]
        )
    elif family == "msc30_42_residue_trig_integral_family":
        assert high.problem_spec["inputs"]["pole_order"] > low.problem_spec["inputs"]["pole_order"]
    elif family == "msc53_55_gauss_bonnet_family":
        assert json.loads(high.final_answer)["genus"] > json.loads(low.final_answer)["genus"]


@pytest.mark.parametrize(
    "generator_id,required_fragments",
    (
        (
            "msc12_finite_field_inverse_word_v1",
            ("JSON list", "ascending-degree", "modulo"),
        ),
        ("msc16_ring_idempotents_word_v1", ("strictly increasing JSON list",)),
        ("msc54_interval_topology_word_v1", ("open", "closed", "compact")),
        (
            "msc55_triangulated_surface_word_v1",
            ("euler_characteristic", "genus", "betti_numbers"),
        ),
        (
            "msc53_55_gauss_bonnet_word_v1",
            ("euler_characteristic", "genus", "betti_numbers"),
        ),
    ),
)
def test_batch3_prompts_state_answer_schemas(
    generator_id: str,
    required_fragments: tuple[str, ...],
) -> None:
    generator = create_generator(generator_id)
    seed = derive_seed(11, generator_id, 0)
    problem = generator.generate(rng_for(seed), 8)
    for fragment in required_fragments:
        assert fragment in problem.problem


def test_complex_residue_matches_direct_series() -> None:
    generator = create_generator("msc30_complex_residue_v1")
    w = sp.Symbol("w")
    for index in range(5):
        problem = generator.generate(
            rng_for(derive_seed(71, "residue-series", index)),
            10,
        )
        values = problem.problem_spec["inputs"]
        center = values["center"]
        order = values["pole_order"]
        polynomial = sum(
            coefficient * (w + center) ** exponent
            for exponent, coefficient in enumerate(values["numerator_coefficients"])
        )
        series = sp.series(polynomial * sp.exp(values["rate"] * w), w, 0, order).removeO()
        expected = sp.expand(series).coeff(w, order - 1)
        assert sp.simplify(sp.sympify(problem.final_answer) - expected) == 0


def test_residue_integral_matches_direct_symbolic_integration() -> None:
    generator = create_generator("msc30_42_residue_trig_integral_v1")
    theta = sp.Symbol("theta", real=True)
    for index, difficulty in enumerate((1, 3, 6, 9)):
        problem = generator.generate(
            rng_for(derive_seed(73, "residue-integral", index)),
            difficulty,
        )
        values = problem.problem_spec["inputs"]
        direct = sp.integrate(
            1 / (values["offset"] + values["amplitude"] * sp.cos(theta)) ** values["pole_order"],
            (theta, 0, 2 * sp.pi),
        )
        assert sp.simplify(sp.sympify(problem.final_answer) - direct) == 0


def test_batch3_registry_contains_all_batch3_generators() -> None:
    registered = set(generator_ids())
    assert set(_all_generator_ids()).issubset(registered)
