from __future__ import annotations

import json
from collections.abc import Iterable
from fractions import Fraction

import pytest
import sympy as sp

from mathfactory.dedup import DedupGate, SplitAssigner, make_structure_hash
from mathfactory.models import GeneratedProblem, RawProblem, VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier, generator_ids
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.storage import build_dataset_record
from mathfactory_rlvr import verify_answer

DEEP_FAMILIES: dict[str, tuple[str, str]] = {
    "msc92_population_equilibria_family": (
        "msc92_population_equilibria_v1",
        "msc92_population_equilibria_word_v1",
    ),
    "msc05_combinatorial_counting_family": (
        "msc05_combinatorial_counting_v1",
        "msc05_combinatorial_counting_word_v1",
    ),
    "msc16_polynomial_ring_division_family": (
        "msc16_polynomial_ring_division_v1",
        "msc16_polynomial_ring_division_word_v1",
    ),
    "msc55_simplicial_complex_homology_family": (
        "msc55_simplicial_complex_homology_v1",
        "msc55_simplicial_complex_homology_word_v1",
    ),
    "msc94_linear_code_family": (
        "msc94_linear_code_v1",
        "msc94_linear_code_word_v1",
    ),
}

INVERSE_FRAMINGS = {
    "msc15_linear_system_family": (
        "msc15_linear_system_v1",
        "msc15_linear_system_inverse_v1",
    ),
    "msc76_channel_flow_profile_family": (
        "msc76_channel_flow_profile_v1",
        "msc76_channel_flow_profile_inverse_v1",
    ),
    "msc80_composite_conduction_family": (
        "msc80_composite_conduction_v1",
        "msc80_composite_conduction_inverse_v1",
    ),
    "msc92_population_equilibria_family": (
        "msc92_population_equilibria_v1",
        "msc92_population_equilibria_inverse_v1",
    ),
}

ERROR_FRAMINGS = {
    "msc05_combinatorial_counting_family": (
        "msc05_combinatorial_counting_v1",
        "msc05_combinatorial_counting_error_detection_v1",
    ),
    "msc16_polynomial_ring_division_family": (
        "msc16_polynomial_ring_division_v1",
        "msc16_polynomial_ring_division_error_detection_v1",
    ),
    "msc55_simplicial_complex_homology_family": (
        "msc55_simplicial_complex_homology_v1",
        "msc55_simplicial_complex_homology_error_detection_v1",
    ),
    "msc94_linear_code_family": (
        "msc94_linear_code_v1",
        "msc94_linear_code_error_detection_v1",
    ),
}


def _deep_generator_ids() -> Iterable[str]:
    for pair in DEEP_FAMILIES.values():
        yield from pair


def _variant_generator_ids() -> Iterable[str]:
    for pair in INVERSE_FRAMINGS.values():
        yield pair[1]
    for pair in ERROR_FRAMINGS.values():
        yield pair[1]


def _all_new_generator_ids() -> tuple[str, ...]:
    return tuple(_deep_generator_ids()) + tuple(_variant_generator_ids())


@pytest.mark.parametrize("generator_id", _all_new_generator_ids())
def test_wave2_batch3_spec_contract_verification_and_rlvr(generator_id: str) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2026, seed_scope, 7)
    problem = generator.generate(rng_for(seed), 5)
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert generator._render(problem.problem_spec) == problem.problem
    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    expected_level = (
        VerificationLevel.L3_STEPS_SYMBOLIC
        if problem.solution_steps
        else VerificationLevel.L2_ANSWER_SYMBOLIC
    )
    assert result.verification_level is expected_level
    assert not verifier.verify(problem, _mutated_candidate(problem)).passed
    assert not verifier.verify(problem, problem.final_answer, ("invalid step",)).passed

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
    assert verify_answer(row.to_dict(), row.final_answer)


@pytest.mark.parametrize("family,pair", tuple(DEEP_FAMILIES.items()))
def test_deep_family_framing_parity_and_split(
    family: str,
    pair: tuple[str, str],
) -> None:
    symbolic = create_generator(pair[0])
    word = create_generator(pair[1])
    assert symbolic.structure_family == word.structure_family == family
    assert symbolic.seed_scope == word.seed_scope == family
    assigner = SplitAssigner()
    for index in range(5):
        seed = derive_seed(17, family, index)
        first = symbolic.generate(rng_for(seed), 5)
        second = word.generate(rng_for(seed), 5)
        assert first.problem_spec == second.problem_spec
        assert first.spec_hash == second.spec_hash
        assert first.structure_key == second.structure_key
        assert first.final_answer == second.final_answer
        assert first.problem != second.problem
        structure_hash = make_structure_hash(family, first.structure_key)
        assert structure_hash == make_structure_hash(family, second.structure_key)
        assert assigner.split_for(structure_hash) == assigner.split_for(
            make_structure_hash(family, second.structure_key)
        )


@pytest.mark.parametrize("family,pair", tuple(INVERSE_FRAMINGS.items()))
def test_inverse_framings_share_structure_and_recover_parameter(
    family: str,
    pair: tuple[str, str],
) -> None:
    base = create_generator(pair[0])
    inverse = create_generator(pair[1])
    assert inverse.framing_type == "inverse"
    assert inverse.structure_family == base.structure_family == family
    assert inverse.seed_scope == base.seed_scope == family
    for difficulty in (1, 5, 10):
        seed = derive_seed(91, family, difficulty)
        original = base.generate(rng_for(seed), difficulty)
        variant = inverse.generate(rng_for(seed), difficulty)
        assert variant.structure_key == original.structure_key
        assert variant.structure_family == original.structure_family
        assert variant.problem_spec != original.problem_spec
        verifier = create_verifier(inverse.verifier_id)
        assert verifier.verify(variant, variant.final_answer).passed
        answer = json.loads(variant.final_answer)
        key = next(iter(answer))
        answer[key] = answer[key] + 1
        assert not verifier.verify(variant, json.dumps(answer)).passed


@pytest.mark.parametrize("family,pair", tuple(ERROR_FRAMINGS.items()))
def test_error_detection_framings_share_structure_and_verify_flaw(
    family: str,
    pair: tuple[str, str],
) -> None:
    base = create_generator(pair[0])
    detector = create_generator(pair[1])
    assert detector.framing_type == "error_detection"
    assert detector.structure_family == base.structure_family == family
    assert detector.seed_scope == base.seed_scope == family
    verifier = create_verifier(detector.verifier_id)
    for difficulty in (1, 5, 10):
        seed = derive_seed(92, family, difficulty)
        original = base.generate(rng_for(seed), difficulty)
        variant = detector.generate(rng_for(seed), difficulty)
        assert variant.structure_key == original.structure_key
        assert variant.problem_spec != original.problem_spec
        assert "Step 0:" in variant.problem
        assert "0-based" in variant.problem
        result = verifier.verify(variant, variant.final_answer)
        assert result.passed, result.errors
        answer = json.loads(variant.final_answer)
        wrong_step = dict(answer)
        wrong_step["flawed_step"] = (answer["flawed_step"] + 1) % len(
            variant.problem_spec["inputs"]["derivation"]
        )
        assert not verifier.verify(variant, json.dumps(wrong_step)).passed
        wrong_value = dict(answer)
        corrected = answer["corrected_value"]
        if isinstance(corrected, int):
            wrong_value["corrected_value"] = corrected + 1
        elif isinstance(corrected, list):
            changed = list(corrected)
            if changed and isinstance(changed[0], list):
                changed[0] = list(changed[0])
                changed[0][0] += 1
            else:
                changed[0] += 1
            wrong_value["corrected_value"] = changed
        else:
            wrong_value["corrected_value"] = "1/2"
        assert not verifier.verify(variant, json.dumps(wrong_value)).passed


@pytest.mark.parametrize(
    "family,base_id,extra_ids",
    (
        (
            "msc15_linear_system_family",
            "msc15_linear_system_v1",
            ("msc15_linear_system_word_v1", "msc15_linear_system_inverse_v1"),
        ),
        (
            "msc05_combinatorial_counting_family",
            "msc05_combinatorial_counting_v1",
            (
                "msc05_combinatorial_counting_word_v1",
                "msc05_combinatorial_counting_error_detection_v1",
            ),
        ),
        (
            "msc94_linear_code_family",
            "msc94_linear_code_v1",
            ("msc94_linear_code_word_v1", "msc94_linear_code_error_detection_v1"),
        ),
    ),
)
def test_new_framings_fit_distinct_framing_cap(
    family: str,
    base_id: str,
    extra_ids: tuple[str, ...],
) -> None:
    gate = DedupGate(framing_cap=5)
    structure_key = None
    framing_types = set()
    for generator_id in (base_id, *extra_ids):
        generator = create_generator(generator_id)
        problem = generator.generate(
            rng_for(derive_seed(55, family, 0)),
            4,
        )
        if structure_key is None:
            structure_key = problem.structure_key
        assert problem.structure_key == structure_key
        framing_types.add(problem.framing_type)
        decision = gate.check_and_add(
            problem_text=problem.problem,
            structure_hash=make_structure_hash(family, problem.structure_key),
            framing_type=problem.framing_type,
        )
        assert decision.accepted, decision.reason
    assert framing_types == {"symbolic", "word_problem", "inverse"} or framing_types == {
        "symbolic",
        "word_problem",
        "error_detection",
    }


def test_quantum_measurement_columns_are_eigenvectors_and_born_rule() -> None:
    generator = create_generator("msc15_81_quantum_measurement_v1")
    for difficulty in (1, 5, 10):
        problem = generator.generate(
            rng_for(derive_seed(77, "quantum-columns", difficulty)),
            difficulty,
        )
        spec = problem.problem_spec
        assert spec is not None
        hamiltonian = sp.Matrix(
            [[sp.Rational(value) for value in row] for row in spec["inputs"]["hamiltonian"]]
        )
        basis = sp.Matrix(
            [[sp.Rational(value) for value in row] for row in spec["inputs"]["basis"]]
        )
        state = sp.Matrix(spec["inputs"]["state"])
        answer = json.loads(problem.final_answer)
        norm_squared = (state.T * state)[0]
        for index, eigenvalue in enumerate(answer["eigenvalues"]):
            column = basis[:, index]
            assert hamiltonian * column == sp.Rational(eigenvalue) * column
            expected = (column.T * state)[0] ** 2 / norm_squared
            assert sp.Rational(answer["probabilities"][index]) == expected


def test_batch2_prose_review_regressions() -> None:
    boost = create_generator("msc83_lorentz_boost_v1")
    single = boost.generate(rng_for(derive_seed(1, "boost prose", 0)), 1)
    assert "1 collinear Lorentz boost along +x" in single.problem
    assert "third (if present)" not in single.problem
    assert "boosts along" not in single.problem
    triple = boost.generate(rng_for(derive_seed(1, "boost prose", 1)), 8)
    assert "3 successive collinear Lorentz boosts" in triple.problem

    vector = create_generator("msc78_vector_field_div_curl_v1")
    vector_problem = vector.generate(rng_for(derive_seed(2, "vector prose", 0)), 5)
    assert "P(x,y,z) =" in vector_problem.problem
    assert "Q(x,y,z) =" in vector_problem.problem
    assert "R(x,y,z) =" in vector_problem.problem
    assert "monomial term" not in vector_problem.problem

    channel = create_generator("msc76_channel_flow_profile_v1")
    channel_problem = channel.generate(
        rng_for(derive_seed(3, "channel prose", 0)),
        5,
    )
    assert channel_problem.problem_spec["inputs"]["gradient_slope"] == 0
    assert "+ (0)*y" not in channel_problem.problem

    recurrence = create_generator("msc39_linear_recurrence_closed_form_v1")
    for difficulty in (1, 5, 10):
        problem = recurrence.generate(
            rng_for(derive_seed(4, "recurrence prose", difficulty)),
            difficulty,
        )
        assert "u(t+0)" not in problem.problem
        assert "u(t)" in problem.problem


def test_batch3_depth_and_math_content() -> None:
    biology = create_generator("msc92_population_equilibria_v1")
    low = biology.generate(rng_for(derive_seed(1, "bio depth", 0)), 1)
    middle = biology.generate(rng_for(derive_seed(1, "bio depth", 1)), 5)
    high = biology.generate(rng_for(derive_seed(1, "bio depth", 2)), 10)
    assert low.problem_spec["inputs"]["model"] == "logistic_harvesting"
    assert middle.problem_spec["inputs"]["model"] == "lotka_volterra"
    assert high.problem_spec["inputs"]["model"] == "sir"
    assert len(json.loads(high.final_answer)["equilibria"][0]) == 3

    counting = create_generator("msc05_combinatorial_counting_v1")
    assert (
        counting.generate(
            rng_for(derive_seed(2, "count depth", 0)),
            1,
        ).problem_spec["inputs"]["mode"]
        == "multinomial"
    )
    assert (
        counting.generate(
            rng_for(derive_seed(2, "count depth", 1)),
            5,
        ).problem_spec["inputs"]["mode"]
        == "derangement"
    )
    assert (
        counting.generate(
            rng_for(derive_seed(2, "count depth", 2)),
            10,
        ).problem_spec["inputs"]["mode"]
        == "inclusion_exclusion"
    )

    rings = create_generator("msc16_polynomial_ring_division_v1")
    ring_low = rings.generate(rng_for(derive_seed(3, "ring depth", 0)), 1)
    ring_high = rings.generate(rng_for(derive_seed(3, "ring depth", 1)), 10)
    assert len(ring_high.problem_spec["inputs"]["divisor"]) > len(
        ring_low.problem_spec["inputs"]["divisor"]
    )

    topology = create_generator("msc55_simplicial_complex_homology_v1")
    top_low = topology.generate(rng_for(derive_seed(4, "top depth", 0)), 1)
    top_high = topology.generate(rng_for(derive_seed(4, "top depth", 1)), 10)
    assert top_high.problem_spec["inputs"]["vertices"] > top_low.problem_spec["inputs"]["vertices"]
    high_answer = json.loads(top_high.final_answer)
    assert high_answer["euler_characteristic"] == top_high.problem_spec["inputs"]["vertices"] - len(
        top_high.problem_spec["inputs"]["edges"]
    ) + len(top_high.problem_spec["inputs"]["triangles"])
    assert sum(high_answer["betti_numbers"]) >= 1

    code = create_generator("msc94_linear_code_v1")
    code_low = code.generate(rng_for(derive_seed(5, "code depth", 0)), 1)
    code_high = code.generate(rng_for(derive_seed(5, "code depth", 1)), 10)
    assert len(code_high.problem_spec["inputs"]["received"]) > len(
        code_low.problem_spec["inputs"]["received"]
    )
    code_answer = json.loads(code_high.final_answer)
    assert Fraction(code_answer["rate"]) == Fraction(
        code_high.problem_spec["inputs"]["information_length"],
        len(code_high.problem_spec["inputs"]["received"]),
    )


def test_deep_families_have_large_high_difficulty_structure_spaces() -> None:
    for generator_id in (
        "msc92_population_equilibria_v1",
        "msc05_combinatorial_counting_v1",
        "msc16_polynomial_ring_division_v1",
        "msc55_simplicial_complex_homology_v1",
        "msc94_linear_code_v1",
    ):
        generator = create_generator(generator_id)
        keys = {
            generator.generate(
                rng_for(derive_seed(812, generator.seed_scope, index)),
                10,
            ).structure_key
            for index in range(150)
        }
        assert len(keys) >= 120, (generator_id, len(keys))


def test_batch3_verifier_robustness_regressions() -> None:
    biology = create_generator("msc92_population_equilibria_v1")
    biology_verifier = create_verifier(biology.verifier_id)

    lv = biology.generate(rng_for(derive_seed(91, "lv-alias", 0)), 5)
    lv_answer = json.loads(lv.final_answer)
    assert lv.problem_spec["inputs"]["model"] == "lotka_volterra"
    lv_answer["stability"] = [
        "unstable" if value == "unstable saddle" else "neutral" for value in lv_answer["stability"]
    ]
    assert biology_verifier.verify(lv, json.dumps(lv_answer)).passed

    sir = biology.generate(rng_for(derive_seed(92, "sir-alias", 0)), 10)
    sir_answer = json.loads(sir.final_answer)
    assert sir.problem_spec["inputs"]["model"] == "sir"
    sir_answer["stability"] = [
        "unstable saddle" if value == "unstable" else value for value in sir_answer["stability"]
    ]
    assert biology_verifier.verify(sir, json.dumps(sir_answer)).passed

    counting_verifier = create_verifier("msc05_combinatorial_counting_verifier_v1")
    malformed = {
        "spec_version": 1,
        "task_type": "combinatorial_counting",
        "inputs": {
            "mode": "inclusion_exclusion",
            "limit": 12,
            "primes": [4, 6],
        },
    }
    malformed_problem = RawProblem(
        problem="Count integers using inclusion-exclusion.",
        final_answer="7",
        answer_format="exact_int",
        msc_codes=("05A10",),
        msc_primary="05",
        branch_name="combinatorics_counting",
        difficulty=1,
        problem_spec=malformed,
    )
    assert not counting_verifier.verify(malformed_problem, "7").passed


def test_wave2_batch3_registry_contains_all_new_generators() -> None:
    registered = set(generator_ids())
    assert len(registered) == 350
    assert set(_all_new_generator_ids()).issubset(registered)
