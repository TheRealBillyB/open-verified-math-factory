from __future__ import annotations

import inspect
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
from mathfactory.verification import CandidateParseError, parse_sympy_expression
from mathfactory_rlvr import verify_answer, verify_answer_details

WAVE2_BATCH2_FAMILIES: dict[str, tuple[str, str]] = {
    "msc08_finite_magma_properties_family": (
        "msc08_finite_magma_properties_v1",
        "msc08_finite_magma_properties_word_v1",
    ),
    "msc17_lie_bracket_family": (
        "msc17_lie_bracket_v1",
        "msc17_lie_bracket_word_v1",
    ),
    "msc39_linear_recurrence_closed_form_family": (
        "msc39_linear_recurrence_closed_form_v1",
        "msc39_linear_recurrence_closed_form_word_v1",
    ),
    "msc44_laplace_transform_family": (
        "msc44_laplace_transform_v1",
        "msc44_laplace_transform_word_v1",
    ),
    "msc74_stress_invariants_family": (
        "msc74_stress_invariants_v1",
        "msc74_stress_invariants_word_v1",
    ),
    "msc76_channel_flow_profile_family": (
        "msc76_channel_flow_profile_v1",
        "msc76_channel_flow_profile_word_v1",
    ),
    "msc78_vector_field_div_curl_family": (
        "msc78_vector_field_div_curl_v1",
        "msc78_vector_field_div_curl_word_v1",
    ),
    "msc80_composite_conduction_family": (
        "msc80_composite_conduction_v1",
        "msc80_composite_conduction_word_v1",
    ),
    "msc81_quantum_expectation_family": (
        "msc81_quantum_expectation_v1",
        "msc81_quantum_expectation_word_v1",
    ),
    "msc83_lorentz_boost_family": (
        "msc83_lorentz_boost_v1",
        "msc83_lorentz_boost_word_v1",
    ),
    "msc15_81_quantum_measurement_family": (
        "msc15_81_quantum_measurement_v1",
        "msc15_81_quantum_measurement_word_v1",
    ),
    "msc34_44_laplace_ode_family": (
        "msc34_44_laplace_ode_v1",
        "msc34_44_laplace_ode_word_v1",
    ),
    "msc15_76_80_channel_heat_coefficients_family": (
        "msc15_76_80_channel_heat_coefficients_v1",
        "msc15_76_80_channel_heat_coefficients_word_v1",
    ),
}

BRIDGE_PREFIX_COUNTS = {
    "msc15_81_quantum_measurement_family": 2,
    "msc34_44_laplace_ode_family": 2,
    "msc15_76_80_channel_heat_coefficients_family": 3,
}


def _all_generator_ids() -> Iterable[str]:
    for pair in WAVE2_BATCH2_FAMILIES.values():
        yield from pair


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_wave2_batch2_generator_spec_contract(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None)
    assert seed_scope is not None
    assert generator.structure_family in WAVE2_BATCH2_FAMILIES
    problem = generator.generate(
        rng_for(derive_seed(2026, seed_scope, 3)),
        5,
    )
    assert problem.problem_spec is not None
    assert problem.spec_hash is not None
    assert problem.structure_family == generator.structure_family
    assert generator._render(problem.problem_spec) == problem.problem


@pytest.mark.parametrize("family,generator_pair", tuple(WAVE2_BATCH2_FAMILIES.items()))
def test_wave2_batch2_framing_parity_and_split(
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
def test_wave2_batch2_verification_and_rlvr(generator_id: str) -> None:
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
def test_wave2_batch2_bridges_are_cross_branch(family: str, minimum: int) -> None:
    generator = create_generator(WAVE2_BATCH2_FAMILIES[family][0])
    problem = generator.generate(rng_for(derive_seed(5, family, 0)), 3)
    assert len({code[:2] for code in problem.msc_codes}) >= minimum


@pytest.mark.parametrize("generator_id", tuple(_all_generator_ids()))
def test_wave2_batch2_difficulty_scales_depth(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    low = generator.generate(rng_for(derive_seed(31, seed_scope, 0)), 1)
    high = generator.generate(rng_for(derive_seed(31, seed_scope, 1)), 10)
    family = generator.structure_family

    if family == "msc08_finite_magma_properties_family":
        assert len(high.problem_spec["inputs"]["table"]) > len(low.problem_spec["inputs"]["table"])
    elif family == "msc17_lie_bracket_family":
        assert len(high.problem_spec["inputs"]["A"]) > len(low.problem_spec["inputs"]["A"])
    elif family == "msc39_linear_recurrence_closed_form_family":
        assert high.problem_spec["inputs"]["order"] > low.problem_spec["inputs"]["order"]
    elif family == "msc44_laplace_transform_family":
        assert high.problem_spec["inputs"]["kind"] in {"exp_sin", "exp_cos"}
        assert low.problem_spec["inputs"]["kind"] == "polynomial"
        assert len(high.problem_spec["inputs"]["coefficients"]) > len(
            low.problem_spec["inputs"]["coefficients"]
        )
    elif family == "msc74_stress_invariants_family":
        assert len(high.problem_spec["inputs"]["tensor"]) > len(
            low.problem_spec["inputs"]["tensor"]
        )
    elif family == "msc76_channel_flow_profile_family":
        assert low.problem_spec["inputs"]["gradient_slope"] == 0
        assert high.problem_spec["inputs"]["gradient_slope"] != 0
        assert low.problem_spec["inputs"]["top_velocity"] == 0
    elif family == "msc78_vector_field_div_curl_family":
        assert len(high.problem_spec["inputs"]["components"][0]) >= len(
            low.problem_spec["inputs"]["components"][0]
        )
        high_degree = max(
            sum(term[1])
            for component in high.problem_spec["inputs"]["components"]
            for term in component
        )
        low_degree = max(
            sum(term[1])
            for component in low.problem_spec["inputs"]["components"]
            for term in component
        )
        assert high_degree > low_degree
    elif family == "msc80_composite_conduction_family":
        assert len(high.problem_spec["inputs"]["layers"]) > len(
            low.problem_spec["inputs"]["layers"]
        )
    elif family == "msc81_quantum_expectation_family":
        assert len(high.problem_spec["inputs"]["hamiltonian"]) > len(
            low.problem_spec["inputs"]["hamiltonian"]
        )
    elif family == "msc83_lorentz_boost_family":
        assert (
            high.problem_spec["inputs"]["boost_count"] > low.problem_spec["inputs"]["boost_count"]
        )
    elif family == "msc15_81_quantum_measurement_family":
        assert len(high.problem_spec["inputs"]["hamiltonian"]) > len(
            low.problem_spec["inputs"]["hamiltonian"]
        )
    elif family == "msc34_44_laplace_ode_family":
        assert len(high.problem_spec["inputs"]["forcing"]) > len(
            low.problem_spec["inputs"]["forcing"]
        )
    elif family == "msc15_76_80_channel_heat_coefficients_family":
        assert len(json.loads(high.final_answer)["velocity_coefficients"]) > len(
            json.loads(low.final_answer)["velocity_coefficients"]
        )
        assert len(json.loads(high.final_answer)["temperature_coefficients"]) > len(
            json.loads(low.final_answer)["temperature_coefficients"]
        )
        assert low.problem_spec["inputs"]["gradient_slope"] == 0
        assert high.problem_spec["inputs"]["gradient_slope"] != 0


@pytest.mark.parametrize(
    "generator_id,required_fragments",
    (
        ("msc08_finite_magma_properties_word_v1", ("associative", "identity", "null")),
        ("msc17_lie_bracket_word_v1", ("bracket", "trace_form")),
        ("msc39_linear_recurrence_closed_form_word_v1", ("u(t+", "closed-form")),
        ("msc44_laplace_transform_word_v1", ("F(s)", "Laplace", "s")),
        ("msc74_stress_invariants_word_v1", ("invariants", "hydrostatic", "von_mises")),
        ("msc76_channel_flow_profile_word_v1", ("u(0)", "u(", "profile")),
        ("msc78_vector_field_div_curl_word_v1", ("divergence", "curl")),
        ("msc80_composite_conduction_word_v1", ("flux", "interface_temperatures")),
        (
            "msc81_quantum_expectation_word_v1",
            ("norm_squared", "expectation", "variance", "commutator"),
        ),
        ("msc83_lorentz_boost_word_v1", ("gamma", "boosted_dt", "added_velocity")),
        ("msc15_81_quantum_measurement_word_v1", ("eigenvalues", "probabilities", "expectation")),
        ("msc34_44_laplace_ode_word_v1", ("laplace", "solution")),
        (
            "msc15_76_80_channel_heat_coefficients_word_v1",
            ("velocity_coefficients", "temperature_coefficients"),
        ),
    ),
)
def test_wave2_batch2_prompts_state_schema(
    generator_id: str,
    required_fragments: tuple[str, ...],
) -> None:
    generator = create_generator(generator_id)
    problem = generator.generate(rng_for(derive_seed(11, generator_id, 0)), 8)
    for fragment in required_fragments:
        assert fragment in problem.problem


def test_equivalent_circuits_use_algebraic_rewrites_not_double_not() -> None:
    generator = create_generator("msc68_circuit_equivalence_v1")
    equivalent_count = 0
    for index in range(100):
        problem = generator.generate(
            rng_for(derive_seed(201, "circuit-rewrite", index)),
            10,
        )
        answer = json.loads(problem.final_answer)
        if not answer["equivalent"]:
            continue
        equivalent_count += 1
        first, second = problem.problem_spec["inputs"]["circuits"]
        first_gates = first["gates"]
        second_gates = second["gates"]
        assert first != second
        assert len(second_gates) >= len(first_gates) + 3
        assert not (
            len(second_gates) == len(first_gates) + 2
            and all(gate["op"] == "NOT" for gate in second_gates[-2:])
        )
    assert equivalent_count > 0


def test_polynomial_verifier_has_no_sympify() -> None:
    from mathfactory.verifiers import polynomials

    assert "sp.sympify(" not in inspect.getsource(polynomials)


def test_wave2_batch1_prose_polish_regressions() -> None:
    matrix = create_generator("msc15_37_matrix_schur_stability_word_v1")
    rendered = matrix._render(
        {
            "inputs": {
                "numerator_matrix": [[1, 0], [0, -1]],
                "scale": 1,
                "matrix_kind": "general",
            }
        }
    )
    assert "(1)/(1)" not in rendered
    assert "[[1, 0], [0, -1]]" in rendered

    oscillator = create_generator("msc26_49_70_forced_oscillator_action_word_v1")
    problem = oscillator.generate(
        rng_for(derive_seed(203, "energy-prose", 0)),
        5,
    )
    assert "E = m/2" not in problem.problem
    assert "E = (" in problem.problem

    fixed = create_generator("msc37_polynomial_fixed_points_v1")
    fixed_problem = fixed.generate(rng_for(derive_seed(204, "poly-prose", 0)), 5)
    assert "*x**0" not in fixed_problem.problem

    series = create_generator("msc45_fredholm_separable_v1")
    series_problem = series.generate(rng_for(derive_seed(205, "ode-prose", 0)), 5)
    assert "*x**0" not in series_problem.problem
    assert "*t**0" not in series_problem.problem


def test_variable_integer_exponent_parser_extension() -> None:
    parsed = parse_sympy_expression("2**t")
    assert parsed == 2 ** sp.Symbol("t")
    with pytest.raises(CandidateParseError):
        parse_sympy_expression("x**t")


def test_wave2_batch2_registry_contains_all_new_generators() -> None:
    registered = set(generator_ids())
    assert len(registered) == 350
    assert set(_all_generator_ids()).issubset(registered)
