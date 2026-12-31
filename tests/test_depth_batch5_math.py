from __future__ import annotations

from typing import Any

from mathfactory.registry import create_verifier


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


def test_automaton_trace_reachability_and_minimization() -> None:
    answer = _derive(
        "msc03_automata_language_verifier_v1",
        "finite_automaton",
        {
            "states": [0, 1],
            "alphabet": ["a"],
            "transition_table": [[1], [1]],
            "start": 0,
            "accepting": [],
            "input_word": "a",
        },
    )
    assert answer == {
        "dfa_trace": [0, 1],
        "accepted": False,
        "reachable_states": [0, 1],
        "minimal_state_count": 1,
    }


def test_heyting_pseudocomplement_negation_and_excluded_middle() -> None:
    answer = _derive(
        "msc06_heyting_lattice_verifier_v1",
        "heyting_lattice",
        {
            "elements": [0, 1, 2],
            "order_pairs": [[a, b] for a in range(3) for b in range(3) if a <= b],
            "a": 1,
            "b": 0,
        },
    )
    assert answer == {
        "meet_a_b": 0,
        "join_a_b": 1,
        "relative_pseudocomplement": 0,
        "negation": 0,
        "double_negation": 2,
        "excluded_middle": False,
        "top": 2,
        "bottom": 0,
    }


def test_eisenstein_coefficients_and_hecke_relations() -> None:
    answer = _derive(
        "msc11_modular_form_verifier_v1",
        "modular_form_hecke",
        {"k": 4, "n_terms": 4, "coprime_pairs": [[2, 3]], "primes": [2]},
    )
    assert answer["q_coefficients"] == ["1", "1", "9", "28", "73"]
    assert answer["hecke_checks"] == [{"m": 2, "n": 3, "lhs": 252, "rhs": 252, "holds": True}]
    assert answer["prime_power_checks"] == [{"p": 2, "lhs": 73, "rhs": 73, "holds": True}]


def test_continued_fraction_convergents_and_determinants() -> None:
    answer = _derive(
        "msc11_continued_fraction_verifier_v1",
        "continued_fraction",
        {"p": 3, "q": 10},
    )
    assert answer == {
        "continued_fraction": [0, 3, 3],
        "convergents": [[0, 1], [1, 3], [3, 10]],
        "determinant_values": [1, -1],
        "determinant_holds": True,
    }


def test_monomial_ideal_dickson_reduction_and_hilbert_function() -> None:
    answer = _derive(
        "msc14_monomial_ideal_verifier_v1",
        "monomial_ideal",
        {
            "variable_count": 2,
            "generators": [[2, 3], [2, 4], [3, 3]],
            "degree_values": [4],
        },
    )
    assert answer["minimal_generators"] == [[2, 3]]
    assert answer["hilbert_values"] == [5]


def test_finite_set_category_composition_classes_and_pullback() -> None:
    answer = _derive(
        "msc18_finite_category_verifier_v1",
        "finite_category",
        {
            "objects": [
                {"name": "A", "elements": [0]},
                {"name": "B", "elements": [0, 1]},
            ],
            "morphisms": [
                {"name": "id_A", "domain": "A", "codomain": "A", "mapping": [0]},
                {"name": "id_B", "domain": "B", "codomain": "B", "mapping": [0, 1]},
                {"name": "f", "domain": "A", "codomain": "B", "mapping": [0]},
            ],
            "pullback_queries": [["f", "f"]],
            "composition_queries": [["id_A", "f"], ["f", "id_B"]],
        },
    )
    assert answer["initial_objects"] == []
    assert answer["terminal_objects"] == ["A"]
    assert answer["morphism_classes"] == [
        {"name": "id_A", "monic": True, "epic": True, "iso": True},
        {"name": "id_B", "monic": True, "epic": True, "iso": True},
        {"name": "f", "monic": True, "epic": False, "iso": False},
    ]
    assert answer["pullbacks"] == [{"f": "f", "g": "f", "pairs": [[0, 0]], "cardinality": 1}]


def test_linear_group_orders_inverse_and_multiplicative_order() -> None:
    answer = _derive(
        "msc20_linear_group_verifier_v1",
        "linear_group",
        {"n": 2, "p": 5, "A": [[1, 1], [0, 1]]},
    )
    assert answer == {
        "gl_order": 480,
        "sl_order": 120,
        "determinant_mod_p": 1,
        "inverse_mod_p": [[1, 4], [0, 1]],
        "multiplicative_order": 5,
    }


def test_weighted_means_cauchy_deficit_and_jensen_gap() -> None:
    answer = _derive(
        "msc26_analytic_inequality_verifier_v1",
        "analytic_inequality",
        {
            "x": ["1/2", "3"],
            "weights": [2, 2],
            "u": [-1, -2],
            "v": [-3, 3],
            "polynomial": "fourth",
        },
    )
    assert answer == {
        "weighted_arithmetic_mean": "7/4",
        "weighted_harmonic_mean": "6/7",
        "cauchy_schwarz_deficit": "81",
        "jensen_value": "1297/32",
        "jensen_at_mean": "2401/256",
        "jensen_gap": "7975/256",
        "jensen_holds": True,
    }


def test_lyapunov_solution_and_sylvester_minors() -> None:
    answer = _derive(
        "msc34_lyapunov_stability_verifier_v1",
        "lyapunov_stability",
        {"A": [[-5, 3], [-5, 0]], "Q": [[10, -6], [-6, 6]]},
    )
    assert answer == {
        "P": [["2", "-1"], ["-1", "1"]],
        "symmetry": True,
        "positive_definite": True,
        "sylvester_minors": ["2", "1"],
        "lyapunov_residual": [["0", "0"], ["0", "0"]],
    }


def test_transport_characteristics_with_time_dependent_source() -> None:
    answer = _derive(
        "msc35_transport_pde_verifier_v1",
        "transport_pde",
        {
            "c": 2,
            "g": [1],
            "f_terms": [["1", [0, 1]]],
            "evaluation_points": [[0, 2]],
        },
    )
    assert answer["solution_terms"] == [["1", [0, 0]], ["1/2", [0, 2]]]
    assert answer["residual_terms"] == []
    assert answer["initial_terms"] == []
    assert answer["evaluations"] == ["3"]


def test_quadratic_map_fixed_orbit_and_multiplier() -> None:
    answer = _derive(
        "msc37_interval_map_verifier_v1",
        "interval_map",
        {"map_type": "quadratic", "r": 2, "x0": "1/2", "steps": 3},
    )
    assert answer == {
        "orbit": ["1/2", "1/2", "1/2", "1/2"],
        "periodic_start": 0,
        "period": 1,
        "multiplier": "0",
        "derivative_factors": ["0", "0", "0"],
    }


def test_reflection_rotation_composition_and_fixed_line() -> None:
    answer = _derive(
        "msc51_reflection_isometry_verifier_v1",
        "reflection_isometry",
        {
            "dimension": 2,
            "triple": [4, 3, 5],
            "normal": [-2, 1],
            "points": [[1, -1], [-1, -2]],
        },
    )
    assert answer == {
        "rotation_matrix": [["4/5", "-3/5"], ["3/5", "4/5"]],
        "reflection_matrix": [["-3/5", "4/5"], ["4/5", "3/5"]],
        "composition_matrix": [["0", "1"], ["1", "0"]],
        "determinant": -1,
        "orientation_preserving": False,
        "transformed_points": [["-1", "1"], ["-2", "-1"]],
        "fixed_space_basis": [["1", "1"]],
        "fixed_dimension": 1,
    }


def test_mm1_and_finite_capacity_queue_metrics() -> None:
    infinite = _derive(
        "msc60_queueing_model_verifier_v1",
        "queueing_model",
        {"mode": "mm1", "lambda": 2, "mu": "8/3", "state_count": 2},
    )
    assert infinite == {
        "traffic_intensity": "3/4",
        "steady_state": ["1/4", "3/16", "9/64"],
        "blocking_probability": "0",
        "mean_queue_length": "3",
        "mean_wait": "3/2",
        "effective_arrival_rate": "2",
        "little_law_holds": True,
        "little_law_difference": "0",
    }
    finite = _derive(
        "msc60_queueing_model_verifier_v1",
        "queueing_model",
        {"mode": "mm1k", "lambda": 1, "mu": 1, "capacity": 2},
    )
    assert finite["traffic_intensity"] == "1"
    assert finite["steady_state"] == ["1/3", "1/3", "1/3"]
    assert finite["blocking_probability"] == "1/3"
    assert finite["mean_queue_length"] == "1"
    assert finite["effective_arrival_rate"] == "2/3"
    assert finite["mean_wait"] == "3/2"
    assert finite["little_law_holds"] is True
    assert finite["little_law_difference"] == "0"


def test_ftcs_heat_grid_evolution() -> None:
    answer = _derive(
        "msc65_ftcs_heat_verifier_v1",
        "ftcs_heat",
        {
            "alpha": "3/2",
            "dt": "4/3",
            "dx": 1,
            "interior_initial": ["-1/2", "-3/2", "1", "1"],
            "left_boundary": 0,
            "right_boundary": -1,
            "steps": 2,
        },
    )
    assert answer["diffusion_number"] == "2"
    assert answer["cfl_stable"] is False
    assert answer["grid_evolution"] == [
        ["-1/2", "-3/2", "1", "1"],
        ["-3/2", "11/2", "-4", "-3"],
        ["31/2", "-55/2", "17", "-1"],
    ]


def test_knapsack_and_huffman_optima() -> None:
    knapsack = _derive(
        "msc68_combinatorial_algorithm_verifier_v1",
        "combinatorial_algorithm",
        {
            "mode": "knapsack",
            "capacity": 4,
            "items": [[2, 3], [3, 4], [2, 5]],
        },
    )
    assert knapsack["optimal_value"] == 8
    assert knapsack["optimal_items"] == [0, 2]
    huffman = _derive(
        "msc68_combinatorial_algorithm_verifier_v1",
        "combinatorial_algorithm",
        {"mode": "huffman", "frequencies": [1, 5, 11]},
    )
    assert huffman["weighted_path_length"] == 23
    assert huffman["code_lengths"] == [1, 2, 2]
    assert huffman["kraft_sum"] == "1"
