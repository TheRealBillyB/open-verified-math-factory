from __future__ import annotations

from typing import Any

from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for


def _derive(verifier_id: str, task_type: str, inputs: dict[str, Any]) -> Any:
    verifier = create_verifier(verifier_id)
    answer, _steps = verifier.derive_solution(
        {
            "spec_version": 1,
            "task_type": task_type,
            "inputs": inputs,
        }
    )
    return answer


def test_finite_relation_closures_and_function_properties() -> None:
    relation = _derive(
        "msc03_relation_theory_verifier_v1",
        "finite_relation",
        {"n": 3, "relation": [[0, 1], [1, 0]]},
    )
    assert relation == {
        "reflexive_closure": [[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]],
        "symmetric_closure": [[0, 1], [1, 0]],
        "transitive_closure": [[0, 0], [0, 1], [1, 0], [1, 1]],
        "is_equivalence": False,
        "equivalence_classes": [],
    }
    function = _derive(
        "msc03_relation_theory_verifier_v1",
        "finite_relation",
        {
            "mode": "function",
            "domain_size": 3,
            "codomain_size": 3,
            "mapping": [0, 0, 1],
        },
    )
    assert function == {
        "image": [0, 1],
        "fibers": [[0, 1], [2], []],
        "injective": False,
        "surjective": False,
        "bijective": False,
    }


def test_partition_conjugate_hooks_tableaux_and_power_sums() -> None:
    answer = _derive(
        "msc05_partition_hooks_verifier_v1",
        "partition_hooks",
        {"partition": [3, 2], "point": [1, 2], "power_exponents": [2, -1]},
    )
    assert answer["conjugate"] == [2, 2, 1]
    assert answer["hook_lengths"] == [[4, 3, 1], [2, 1]]
    assert answer["hook_product"] == 24
    assert answer["standard_tableau_count"] == 5
    assert answer["power_sums"] == ["5", "3/2"]


def test_binary_quadratic_form_gauss_reduction_transform() -> None:
    answer = _derive(
        "msc11_binary_quadratic_form_verifier_v1",
        "binary_quadratic_form",
        {"a": 2, "b": 3, "c": 2},
    )
    assert answer["discriminant"] == -7
    assert answer["reduced_form"] == [1, 1, 2]
    assert answer["transform"] == [[-1, -1], [1, 0]]
    assert answer["is_reduced"] is False


def test_quadratic_integer_ring_basis_norm_and_splitting() -> None:
    answer = _derive(
        "msc11_quadratic_integer_ring_verifier_v1",
        "quadratic_integer_ring",
        {"d": -3, "coords": [0, 1], "p": 3},
    )
    assert answer == {
        "integral_basis": ["1", "(1+sqrt(-3))/2"],
        "field_discriminant": -3,
        "element_norm": "1",
        "is_unit": True,
        "prime_splitting": "ramified",
    }


def test_gaussian_integer_division_gcd_and_associates() -> None:
    answer = _derive(
        "msc13_gaussian_integer_verifier_v1",
        "gaussian_integer",
        {"z": [1, 2], "w": [2, -1]},
    )
    assert answer["nz"] == 5
    assert answer["nw"] == 5
    assert answer["quotient"] == [0, 1]
    assert answer["remainder"] == [0, 0]
    assert answer["gcd"] == [1, 2]
    assert answer["gcd_norm"] == 5
    assert answer["associates"] == [[-2, 1], [-1, -2], [1, 2], [2, -1]]
    assert answer["z_is_unit"] is False
    assert answer["w_is_unit"] is False
    assert answer["are_associates"] is True


def test_group_algebra_idempotent_and_inverse() -> None:
    answer = _derive(
        "msc16_group_algebra_verifier_v1",
        "group_algebra",
        {"n": 2, "a": ["1/2", "1/2"], "b": [1, 2]},
    )
    assert answer == {
        "cyclic_product": ["3/2", "3/2"],
        "augmentation_a": "1",
        "augmentation_b": "3",
        "trace_a": "1/2",
        "idempotent_a": True,
        "inverse_a": None,
    }


def test_free_word_reduction_cyclic_reduction_and_conjugacy() -> None:
    answer = _derive(
        "msc20_free_group_word_verifier_v1",
        "free_group_word",
        {"rank": 2, "word": [1, 2, -1], "second_word": [2]},
    )
    assert answer == {
        "reduced_word": [1, 2, -1],
        "cyclic_reduction": [2],
        "inverse_word": [1, -2, -1],
        "abelianization": [0, 1],
        "conjugate_to_second": True,
    }


def test_complex_power_series_radius_partial_sums_and_product() -> None:
    answer = _derive(
        "msc30_complex_power_series_verifier_v1",
        "complex_power_series",
        {
            "mode": "geometric",
            "initial": ["1", "0"],
            "q": "1/2",
            "terms": 3,
            "z": ["1", "1"],
            "second_coefficients": [["1", "0"], ["1", "0"]],
        },
    )
    assert answer["coefficients"] == [["1", "0"], ["1/2", "0"], ["1/4", "0"]]
    assert answer["radius"] == "2"
    assert answer["partial_sums"] == [["1", "0"], ["3/2", "1/2"], ["3/2", "1"]]
    assert answer["cauchy_product"] == [
        ["1", "0"],
        ["3/2", "0"],
        ["3/4", "0"],
        ["1/4", "0"],
    ]


def test_gamma_beta_and_pochhammer_values() -> None:
    answer = _derive(
        "msc33_gamma_beta_verifier_v1",
        "gamma_beta",
        {"n": 4, "m": 3, "x": "-2/3", "k": 4},
    )
    assert answer == {
        "gamma_integer": "6",
        "gamma_half_over_sqrt_pi": "105/16",
        "beta": "1/60",
        "pochhammer": "-56/81",
    }


def test_norms_operator_norms_and_holder_margin() -> None:
    answer = _derive(
        "msc46_normed_space_verifier_v1",
        "normed_space",
        {"v": [2, -1, 3], "w": [4, 0, -2], "A": [[1, 2, -1], [0, 3, 4]]},
    )
    assert answer == {
        "norm_1": 6,
        "norm_2_squared": 14,
        "norm_infinity": 3,
        "matrix_norm_1": 5,
        "matrix_norm_infinity": 7,
        "dual_pairing": "2",
        "holder_margin": "22",
        "holder_holds": True,
    }


def test_concentration_tails_and_exact_bound_slack() -> None:
    answer = _derive(
        "msc60_concentration_bound_verifier_v1",
        "concentration_bound",
        {"outcomes": [[0, 1], [1, 1], [2, 1]], "a": 2, "k": "1"},
    )
    assert answer == {
        "mean": "1",
        "variance": "2/3",
        "markov_bound": "1/2",
        "chebyshev_bound": "2/3",
        "tail_ge": "1/3",
        "tail_abs_deviation_ge": "2/3",
        "markov_slack": "1/6",
        "chebyshev_slack": "0",
        "bounds_hold": True,
    }


def test_bayes_posterior_expected_loss_and_action() -> None:
    answer = _derive(
        "msc62_bayes_decision_verifier_v1",
        "bayes_decision",
        {
            "states": ["s0", "s1"],
            "actions": ["a0", "a1"],
            "prior_weights": [1, 3],
            "likelihoods": [[1, 1], [1, 3]],
            "observed": 1,
            "loss_table": [["0", "2"], ["2", "0"]],
        },
    )
    assert answer == {
        "posterior": ["1/10", "9/10"],
        "posterior_expected_loss": ["9/5", "1/5"],
        "bayes_action": "a1",
        "bayes_risk": "1/5",
    }


def test_string_edit_distance_prefix_function_and_period() -> None:
    answer = _derive(
        "msc68_string_algorithm_verifier_v1",
        "string_algorithm",
        {"source": "kitten", "target": "sitting", "pattern": "ababa"},
    )
    assert answer["edit_distance"] == 3
    assert answer["prefix_function"] == [0, 0, 1, 2, 3]
    assert answer["shortest_period"] == 2


def test_voting_cycle_margins_borda_copeland_and_condorcet() -> None:
    answer = _derive(
        "msc91_voting_theory_verifier_v1",
        "voting_theory",
        {
            "candidates": ["Alice", "Bao", "Carla"],
            "ballots": [[0, 1, 2], [1, 2, 0], [2, 0, 1]],
        },
    )
    assert answer == {
        "pairwise_margins": [[0, 1, -1], [-1, 0, 1], [1, -1, 0]],
        "borda_scores": [3, 3, 3],
        "copeland_scores": ["1", "1", "1"],
        "condorcet_winner": None,
    }


def test_bayes_generator_exercises_all_structured_loss_families() -> None:
    generator = create_generator("msc62_bayes_decision_v1")
    verifier = create_verifier(generator.verifier_id)
    seen: set[str] = set()
    for index in range(60):
        problem = generator.generate(
            rng_for(derive_seed(31, generator.seed_scope, index)),
            10,
        )
        loss_type = problem.problem_spec["inputs"]["loss_type"]
        seen.add(loss_type)
        result = verifier.verify(
            problem,
            problem.final_answer,
            problem.solution_steps,
        )
        assert result.passed, result.errors
    assert seen == {"quadratic", "absolute", "zero_one"}


def test_discrete_control_transfer_markov_and_dc_gain() -> None:
    answer = _derive(
        "msc93_discrete_control_verifier_v1",
        "discrete_control",
        {"A": [[2]], "B": [[3]], "C": [[4]], "D": 5, "markov_steps": 3},
    )
    assert answer == {
        "denominator": ["-2", "1"],
        "numerator": ["2", "5"],
        "markov_parameters": ["5", "12", "24", "48"],
        "dc_gain": "-7",
    }
