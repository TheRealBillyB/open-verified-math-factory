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

WAVE2_BATCH1_FAMILIES: dict[str, tuple[str, str]] = {
    "msc14_plane_curve_tangent_family": (
        "msc14_plane_curve_tangent_v1",
        "msc14_plane_curve_tangent_word_v1",
    ),
    "msc18_chain_complex_homology_family": (
        "msc18_chain_complex_homology_v1",
        "msc18_chain_complex_homology_word_v1",
    ),
    "msc33_legendre_expansion_family": (
        "msc33_legendre_expansion_v1",
        "msc33_legendre_expansion_word_v1",
    ),
    "msc37_polynomial_fixed_points_family": (
        "msc37_polynomial_fixed_points_v1",
        "msc37_polynomial_fixed_points_word_v1",
    ),
    "msc45_fredholm_separable_family": (
        "msc45_fredholm_separable_v1",
        "msc45_fredholm_separable_word_v1",
    ),
    "msc46_gram_schmidt_polynomial_family": (
        "msc46_gram_schmidt_polynomial_v1",
        "msc46_gram_schmidt_polynomial_word_v1",
    ),
    "msc47_rayleigh_quotient_family": (
        "msc47_rayleigh_quotient_v1",
        "msc47_rayleigh_quotient_word_v1",
    ),
    "msc49_euler_lagrange_extremal_family": (
        "msc49_euler_lagrange_extremal_v1",
        "msc49_euler_lagrange_extremal_word_v1",
    ),
    "msc68_circuit_equivalence_family": (
        "msc68_circuit_equivalence_v1",
        "msc68_circuit_equivalence_word_v1",
    ),
    "msc70_normal_mode_frequencies_family": (
        "msc70_normal_mode_frequencies_v1",
        "msc70_normal_mode_frequencies_word_v1",
    ),
    "msc15_37_matrix_schur_stability_family": (
        "msc15_37_matrix_schur_stability_v1",
        "msc15_37_matrix_schur_stability_word_v1",
    ),
    "msc33_46_legendre_projection_family": (
        "msc33_46_legendre_projection_v1",
        "msc33_46_legendre_projection_word_v1",
    ),
    "msc26_49_70_forced_oscillator_action_family": (
        "msc26_49_70_forced_oscillator_action_v1",
        "msc26_49_70_forced_oscillator_action_word_v1",
    ),
}

BRIDGE_PREFIX_COUNTS = {
    "msc15_37_matrix_schur_stability_family": 2,
    "msc33_46_legendre_projection_family": 2,
    "msc26_49_70_forced_oscillator_action_family": 3,
}


def _all_generator_ids() -> Iterable[str]:
    for pair in WAVE2_BATCH1_FAMILIES.values():
        yield from pair


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_wave2_batch1_generator_spec_contract(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None)
    assert seed_scope is not None
    assert generator.structure_family in WAVE2_BATCH1_FAMILIES
    problem = generator.generate(
        rng_for(derive_seed(2026, seed_scope, 3)),
        5,
    )
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert generator._render(problem.problem_spec) == problem.problem


@pytest.mark.parametrize("family,generator_pair", tuple(WAVE2_BATCH1_FAMILIES.items()))
def test_wave2_batch1_framing_parity_and_split(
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
def test_wave2_batch1_verification_and_rlvr(generator_id: str) -> None:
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
    if problem.solution_steps:
        assert verification.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    else:
        assert verification.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC
    assert not verifier.verify(problem, _mutated_candidate(problem)).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        ("bogus step",),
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
    row = build_dataset_record(generated, verification, split="train")
    assert verify_answer(row.to_dict(), row.final_answer)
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
    assert details["verification_level"] == (
        "L3_STEPS_SYMBOLIC" if row.solution_steps else "L2_ANSWER_SYMBOLIC"
    )


@pytest.mark.parametrize("family,minimum", tuple(BRIDGE_PREFIX_COUNTS.items()))
def test_wave2_batch1_bridges_are_cross_branch(family: str, minimum: int) -> None:
    generator = create_generator(WAVE2_BATCH1_FAMILIES[family][0])
    problem = generator.generate(rng_for(derive_seed(5, family, 0)), 3)
    assert len({code[:2] for code in problem.msc_codes}) >= minimum


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_wave2_batch1_difficulty_scales_depth(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    low = generator.generate(rng_for(derive_seed(31, seed_scope, 0)), 1)
    high = generator.generate(rng_for(derive_seed(31, seed_scope, 1)), 10)
    family = generator.structure_family

    if family == "msc14_plane_curve_tangent_family":
        assert high.problem_spec["inputs"]["degree"] > low.problem_spec["inputs"]["degree"]
    elif family == "msc18_chain_complex_homology_family":
        assert len(high.problem_spec["inputs"]["dimensions"]) > len(
            low.problem_spec["inputs"]["dimensions"]
        )
    elif family == "msc33_legendre_expansion_family":
        assert high.problem_spec["inputs"]["degree"] > low.problem_spec["inputs"]["degree"]
    elif family == "msc37_polynomial_fixed_points_family":
        assert len(high.problem_spec["inputs"]["coefficients"]) > len(
            low.problem_spec["inputs"]["coefficients"]
        )
        assert len(json.loads(high.final_answer)["fixed_points"]) > len(
            json.loads(low.final_answer)["fixed_points"]
        )
    elif family == "msc45_fredholm_separable_family":
        assert len(high.problem_spec["inputs"]["kernel"]) > len(
            low.problem_spec["inputs"]["kernel"]
        )
        assert len(high.problem_spec["inputs"]["forcing"]) > len(
            low.problem_spec["inputs"]["forcing"]
        )
    elif family == "msc46_gram_schmidt_polynomial_family":
        assert high.problem_spec["inputs"]["degree"] > low.problem_spec["inputs"]["degree"]
    elif family == "msc47_rayleigh_quotient_family":
        assert len(high.problem_spec["inputs"]["matrix"]) > len(
            low.problem_spec["inputs"]["matrix"]
        )
    elif family == "msc49_euler_lagrange_extremal_family":
        assert len(high.problem_spec["inputs"]["forcing"]) > len(
            low.problem_spec["inputs"]["forcing"]
        )
        assert high.problem_spec["inputs"]["k"] > low.problem_spec["inputs"]["k"]
    elif family == "msc68_circuit_equivalence_family":
        assert high.problem_spec["inputs"]["variables"] > low.problem_spec["inputs"]["variables"]
        assert len(high.problem_spec["inputs"]["circuits"][0]["gates"]) > len(
            low.problem_spec["inputs"]["circuits"][0]["gates"]
        )
    elif family == "msc70_normal_mode_frequencies_family":
        assert len(high.problem_spec["inputs"]["mass"]) > len(low.problem_spec["inputs"]["mass"])
    elif family == "msc15_37_matrix_schur_stability_family":
        assert low.problem_spec["inputs"]["matrix_kind"] == "triangular"
        assert high.problem_spec["inputs"]["matrix_kind"] == "symmetric"
    elif family == "msc33_46_legendre_projection_family":
        assert (
            high.problem_spec["inputs"]["target_degree"]
            > low.problem_spec["inputs"]["target_degree"]
        )
    elif family == "msc26_49_70_forced_oscillator_action_family":
        assert high.problem_spec["inputs"]["frequency"] > low.problem_spec["inputs"]["frequency"]


@pytest.mark.parametrize(
    "generator_id,required_fragments",
    (
        ("msc14_plane_curve_tangent_word_v1", ("slope", "intercept", "exact rational")),
        ("msc18_chain_complex_homology_word_v1", ("betti_numbers", "ascending")),
        ("msc33_legendre_expansion_word_v1", ("coefficients", "ascending")),
        ("msc37_polynomial_fixed_points_word_v1", ("fixed_points", "stability")),
        ("msc47_rayleigh_quotient_word_v1", ("rayleigh", "residual_squared", "is_eigenvector")),
        ("msc68_circuit_equivalence_word_v1", ("equivalent", "counterexample", "bit list")),
        ("msc70_normal_mode_frequencies_word_v1", ("frequencies_squared", "increasing")),
        ("msc15_37_matrix_schur_stability_word_v1", ("trace", "determinant", "schur_stable")),
        ("msc33_46_legendre_projection_word_v1", ("projection", "squared_error")),
        (
            "msc26_49_70_forced_oscillator_action_word_v1",
            ("trajectory", "energy", "conserved"),
        ),
    ),
)
def test_wave2_batch1_prompts_state_schema(
    generator_id: str,
    required_fragments: tuple[str, ...],
) -> None:
    generator = create_generator(generator_id)
    problem = generator.generate(rng_for(derive_seed(11, generator_id, 0)), 8)
    for fragment in required_fragments:
        assert fragment in problem.problem


def test_circuit_equivalence_uses_z3_and_counterexamples() -> None:
    generator = create_generator("msc68_circuit_equivalence_v1")
    verifier = create_verifier(generator.verifier_id)
    for index in range(20):
        problem = generator.generate(
            rng_for(derive_seed(101, "circuit-z3", index)),
            7,
        )
        candidate = json.loads(problem.final_answer)
        if candidate["equivalent"]:
            candidate["equivalent"] = False
            candidate["counterexample"] = [0] * problem.problem_spec["inputs"]["variables"]
            assert not verifier.verify(problem, json.dumps(candidate)).passed
        else:
            candidate["equivalent"] = True
            candidate["counterexample"] = None
            assert not verifier.verify(problem, json.dumps(candidate)).passed


def test_forced_oscillator_energy_and_boundary_are_checked() -> None:
    generator = create_generator("msc26_49_70_forced_oscillator_action_v1")
    verifier = create_verifier(generator.verifier_id)
    problem = generator.generate(
        rng_for(derive_seed(103, "oscillator-energy", 0)),
        8,
    )
    candidate = json.loads(problem.final_answer)
    candidate["energy"] = f"({candidate['energy']}) + 1"
    assert not verifier.verify(problem, json.dumps(candidate)).passed

    candidate = json.loads(problem.final_answer)
    candidate["trajectory"] = "t"
    assert not verifier.verify(problem, json.dumps(candidate)).passed


def test_wave1_prose_polish_regressions() -> None:
    from mathfactory.generators.logic_sat import LogicSatGenerator
    from mathfactory.generators.series import _series_term_text

    assert "(3*n + 2)/(n*(n + 1)*(n + 2))" in _series_term_text([1, 1, -2])

    lp = create_generator("msc90_linear_program_word_v1")
    lp_problem = lp.generate(rng_for(derive_seed(1, "lp-prose", 0)), 5)
    for key in ("x", "y", "objective"):
        assert key in lp_problem.problem

    quadratic = create_generator("msc26_90_quadratic_constraint_word_v1")
    quadratic_problem = quadratic.generate(
        rng_for(derive_seed(1, "quadratic-prose", 0)),
        5,
    )
    for key in ("x", "y", "lambda", "objective"):
        assert key in quadratic_problem.problem

    linear = create_generator("msc15_linear_system_word_v1")
    linear_problem = linear.generate(rng_for(derive_seed(1, "linear-prose", 0)), 5)
    assert "JSON column matrix" in linear_problem.problem
    assert "1 column" in linear_problem.problem

    ode = create_generator("msc34_linear_ode_word_v1")
    rendered = ode._render({"inputs": {"a": -2, "b": 0, "y0": -3}})
    assert "temperature deviation" in rendered
    assert "+ (0)" not in rendered

    logic = LogicSatGenerator()
    for index in range(100):
        problem = logic.generate(rng_for(derive_seed(1, "logic-clauses", index)), 10)
        clauses = problem.problem_spec["inputs"]["clauses"]
        canonical = [
            tuple(sorted((variable, polarity) for variable, polarity in clause))
            for clause in clauses
        ]
        assert len(canonical) == len(set(canonical))


def test_wave2_batch1_registry_contains_all_new_generators() -> None:
    registered = set(generator_ids())
    assert len(registered) == 350
    assert set(_all_generator_ids()).issubset(registered)
