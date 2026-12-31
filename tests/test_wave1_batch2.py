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

WAVE1_BATCH2_FAMILIES: dict[str, tuple[str, str]] = {
    "msc06_divisibility_lattice_family": (
        "msc06_divisibility_lattice_v1",
        "msc06_divisibility_lattice_word_v1",
    ),
    "msc20_permutation_order_family": (
        "msc20_permutation_order_v1",
        "msc20_permutation_order_word_v1",
    ),
    "msc35_heat_mode_family": (
        "msc35_heat_mode_v1",
        "msc35_heat_mode_word_v1",
    ),
    "msc51_triangle_area_family": (
        "msc51_triangle_area_v1",
        "msc51_triangle_area_word_v1",
    ),
    "msc91_zero_sum_saddle_family": (
        "msc91_zero_sum_saddle_v1",
        "msc91_zero_sum_saddle_word_v1",
    ),
    "msc94_hamming74_family": (
        "msc94_hamming74_v1",
        "msc94_hamming74_word_v1",
    ),
    "msc15_93_controllability_family": (
        "msc15_93_controllability_v1",
        "msc15_93_controllability_word_v1",
    ),
    "msc60_62_bayes_posterior_family": (
        "msc60_62_bayes_posterior_v1",
        "msc60_62_bayes_posterior_word_v1",
    ),
    "msc26_42_fourier_linear_family": (
        "msc26_42_fourier_linear_v1",
        "msc26_42_fourier_linear_word_v1",
    ),
}

CROSS_BRANCH_FAMILIES = {
    "msc15_93_controllability_family",
    "msc60_62_bayes_posterior_family",
    "msc26_42_fourier_linear_family",
}


def _all_generator_ids() -> Iterable[str]:
    for pair in WAVE1_BATCH2_FAMILIES.values():
        yield from pair


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_batch2_generator_has_spec_and_family_contract(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None)
    assert seed_scope is not None
    assert generator.structure_family in WAVE1_BATCH2_FAMILIES
    seed = derive_seed(2026, seed_scope, 3)
    problem = generator.generate(rng_for(seed), 5)
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert generator._render(problem.problem_spec) == problem.problem


@pytest.mark.parametrize("family,generator_pair", tuple(WAVE1_BATCH2_FAMILIES.items()))
def test_batch2_framings_share_spec_structure_and_split(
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
def test_batch2_verification_and_rlvr_round_trip(generator_id: str) -> None:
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
    assert details["verification_level"] == (
        "L3_STEPS_SYMBOLIC" if row.solution_steps else "L2_ANSWER_SYMBOLIC"
    )
    assert not verify_answer(row.to_dict(), row.final_answer, steps=("bogus step",))


@pytest.mark.parametrize("family", tuple(CROSS_BRANCH_FAMILIES))
def test_batch2_bridge_families_are_cross_branch(family: str) -> None:
    generator = create_generator(WAVE1_BATCH2_FAMILIES[family][0])
    seed = derive_seed(5, family, 0)
    problem = generator.generate(rng_for(seed), 3)
    assert len({code[:2] for code in problem.msc_codes}) >= 2


def test_bayesian_prompt_uses_actual_hypothesis_count() -> None:
    generator = create_generator("msc60_62_bayes_posterior_v1")
    for difficulty in (1, 6, 10):
        seed = derive_seed(2026, "msc60_62_bayes_posterior_family", difficulty)
        problem = generator.generate(rng_for(seed), difficulty)
        count = len(problem.problem_spec["inputs"]["prior_weights"])
        assert problem.problem.startswith(f"{count} hypotheses have prior weights")
        assert "Three hypotheses" not in problem.problem or count == 3


def test_fourier_difficulty_adds_terms_and_nonzero_a1() -> None:
    generator = create_generator("msc26_42_fourier_linear_v1")
    assert generator.msc_codes == ("26A42", "42A16")
    low = generator.generate(rng_for(derive_seed(1, "fourier-depth", 0)), 2)
    high = generator.generate(rng_for(derive_seed(1, "fourier-depth", 1)), 10)
    assert low.problem_spec["task_type"] == "fourier_series"
    high_terms = high.problem_spec["inputs"]["terms"]
    assert any(term["kind"] == "power" and term["exponent"] >= 3 for term in high_terms)
    assert any(term["kind"] in {"cos", "sin"} for term in high_terms)
    assert high.final_answer != low.final_answer

    saw_nonzero_a1 = False
    for index in range(10):
        problem = generator.generate(
            rng_for(derive_seed(7, "fourier-a1", index)),
            10,
        )
        answer = json.loads(problem.final_answer)
        if answer["a1"] not in {"0", "0.0"}:
            saw_nonzero_a1 = True
            break
    assert saw_nonzero_a1


def test_heat_difficulty_uses_multiple_modes() -> None:
    generator = create_generator("msc35_heat_mode_v1")
    low = generator.generate(rng_for(derive_seed(2, "heat-depth", 0)), 2)
    high = generator.generate(rng_for(derive_seed(2, "heat-depth", 1)), 10)
    assert len(low.problem_spec["inputs"]["terms"]) == 1
    assert len(high.problem_spec["inputs"]["terms"]) == 3
    assert high.problem.count("sin(") >= 3


def test_lattice_difficulty_scales_prime_factors_and_size() -> None:
    generator = create_generator("msc06_divisibility_lattice_v1")
    low_values = []
    high_values = []
    for index in range(20):
        low = generator.generate(rng_for(derive_seed(3, "lattice-low", index)), 1)
        high = generator.generate(rng_for(derive_seed(3, "lattice-high", index)), 10)
        low_values.append(low.problem_spec["inputs"]["n"])
        high_values.append(high.problem_spec["inputs"]["n"])
    assert sum(high_values) / len(high_values) > sum(low_values) / len(low_values)
    assert max(high_values) > max(low_values)


@pytest.mark.parametrize(
    "generator_id,required_fragments",
    (
        (
            "msc26_42_fourier_linear_word_v1",
            ("a0", "a1", "b1", "a0 + a1*cos(x) + b1*sin(x)"),
        ),
        (
            "msc91_zero_sum_saddle_word_v1",
            ("value", "row", "column", "0-based"),
        ),
        (
            "msc94_hamming74_v1",
            ("even parity", "1, 2, and 4", "data", "error_position"),
        ),
        (
            "msc94_hamming74_word_v1",
            ("even", "1, 2, and 4", "data", "error_position"),
        ),
    ),
)
def test_word_prompts_state_json_keys_and_conventions(
    generator_id: str,
    required_fragments: tuple[str, ...],
) -> None:
    generator = create_generator(generator_id)
    seed = derive_seed(11, generator_id, 0)
    problem = generator.generate(rng_for(seed), 8)
    for fragment in required_fragments:
        assert fragment in problem.problem


def test_fourier_formulas_match_direct_symbolic_integration() -> None:
    generator = create_generator("msc26_42_fourier_linear_v1")
    x = sp.Symbol("x")
    for index in range(2):
        problem = generator.generate(
            rng_for(derive_seed(19, "fourier-integrals", index)),
            10,
        )
        answer = json.loads(problem.final_answer)
        function = sum(
            int(term["coefficient"])
            * (
                x ** int(term["exponent"])
                if term["kind"] == "power"
                else sp.cos(int(term["mode"]) * x)
                if term["kind"] == "cos"
                else sp.sin(int(term["mode"]) * x)
            )
            for term in problem.problem_spec["inputs"]["terms"]
        )
        expected = (
            sp.integrate(function, (x, -sp.pi, sp.pi)) / (2 * sp.pi),
            sp.integrate(function * sp.cos(x), (x, -sp.pi, sp.pi)) / sp.pi,
            sp.integrate(function * sp.sin(x), (x, -sp.pi, sp.pi)) / sp.pi,
        )
        for key, expected_value in zip(("a0", "a1", "b1"), expected, strict=True):
            assert sp.simplify(sp.sympify(answer[key]) - expected_value) == 0


def test_batch2_registry_contains_all_batch2_generators() -> None:
    registered = set(generator_ids())
    assert set(_all_generator_ids()).issubset(registered)
