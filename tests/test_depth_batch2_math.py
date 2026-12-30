from __future__ import annotations

import json
from fractions import Fraction
from typing import Any

import pytest

from mathfactory.models import RawProblem
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.verification import CandidateParseError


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


def test_bibd_complete_design_parameters() -> None:
    answer = _derive(
        "msc05_design_completion_verifier_v1",
        "msc05_design_completion",
        {
            "mode": "bibd",
            "v": 5,
            "k": 2,
            "missing_parameter": "r",
            "given": {"v": 5, "k": 2, "b": 10, "lambda": 1},
        },
    )
    assert answer["b"] == 10
    assert answer["r"] == 4
    assert answer["lambda"] == 1
    assert answer["identities_hold"] is True


def test_graph_kirchhoff_tree_count_and_distances() -> None:
    answer = _derive(
        "msc05_graph_spanning_paths_verifier_v1",
        "msc05_graph_spanning_paths",
        {
            "n": 4,
            "source": 0,
            "edges": [
                [0, 1, 2],
                [1, 2, 1],
                [2, 3, 1],
                [0, 3, 4],
                [0, 2, 2],
            ],
        },
    )
    assert answer["spanning_trees"] == 8
    assert answer["distances"] == [0, 2, 2, 3]


def test_lucas_matrix_power_and_pisano_period() -> None:
    sequence = _derive(
        "msc11_modular_sequence_verifier_v1",
        "modular_sequence",
        {"mode": "sequence", "P": 1, "Q": -1, "n": 10, "modulus": 1000},
    )
    assert sequence["x_n_mod"] == 55
    assert sequence["L_n_mod"] == 123
    assert sequence["matrix_power"] == [[89, 55], [55, 34]]
    pisano = _derive(
        "msc11_modular_sequence_verifier_v1",
        "modular_sequence",
        {"mode": "pisano", "modulus": 10},
    )
    assert pisano["period"] == 60


def test_bibd_rejects_unhashable_missing_parameter() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc05_design_completion_verifier_v1",
            "msc05_design_completion",
            {
                "mode": "bibd",
                "v": 5,
                "k": 2,
                "missing_parameter": [],
                "given": {"v": 5, "k": 2, "b": 10, "lambda": 1},
            },
        )


def test_multiplicative_functions_and_smooth_numbers() -> None:
    factorization = _derive(
        "msc11_multiplicative_functions_verifier_v1",
        "multiplicative_functions",
        {"mode": "factorization", "n": 12},
    )
    assert factorization == {
        "factorization": [[2, 2], [3, 1]],
        "omega": 2,
        "Omega": 3,
        "radical": 6,
        "mobius": 0,
    }
    smooth = _derive(
        "msc11_multiplicative_functions_verifier_v1",
        "multiplicative_functions",
        {"mode": "smooth_count", "B": 2, "x": 10},
    )
    assert smooth == {"smooth_count": 4, "smooth_numbers": [1, 2, 4, 8]}
    chebyshev = _derive(
        "msc11_multiplicative_functions_verifier_v1",
        "multiplicative_functions",
        {"mode": "chebyshev", "lower": 10, "x": 16},
    )
    assert chebyshev["theta_terms"] == [[11, 1], [13, 1]]
    assert chebyshev["psi_terms"] == [[2, 1], [11, 1], [13, 1]]
    assert chebyshev["theta_term_count"] == 2
    assert chebyshev["psi_term_count"] == 3


def test_resultant_common_root_and_membership() -> None:
    sylvester_sign = _derive(
        "msc13_resultant_membership_verifier_v1",
        "resultant_membership",
        {
            "mode": "univariate",
            "f": [-3, 1],
            "g": [0, 0, 0, 1],
            "h": [0],
        },
    )
    assert sylvester_sign["resultant"] == 27

    answer = _derive(
        "msc13_resultant_membership_verifier_v1",
        "resultant_membership",
        {
            "mode": "univariate",
            "f": [-1, 1],
            "g": [-1, 1],
            "h": [0, 1],
        },
    )
    assert answer["resultant"] == 0
    assert answer["gcd_degree"] == 1
    assert answer["common_root_count"] == 1
    assert answer["h_in_ideal"] is False
    assert answer["h_remainder_mod_gcd"] == ["1"]
    bivariate = _derive(
        "msc13_resultant_membership_verifier_v1",
        "resultant_membership",
        {
            "mode": "bivariate",
            "f": [[0, 1], [0, 0]],
            "g": [[0, 0, 1], [-1, 0, 0]],
        },
    )
    assert bivariate["resultant_y"] == [0, -1]
    assert bivariate["resultant_at_y0"] == 0
    assert bivariate["common_root_at_y0"] is True


def test_bivariate_resultant_uses_sylvester_sign_for_large_matrices() -> None:
    answer = _derive(
        "msc13_resultant_membership_verifier_v1",
        "resultant_membership",
        {
            "mode": "bivariate",
            "f": [[-3, 1, 0, 0], [0, 0, 0, -1], [0, 0, 0, 1]],
            "g": [
                [-3, 1, -3, 1, 0, 0],
                [0, 0, 0, 0, 0, -1],
                [0, 0, 0, 0, 0, 1],
            ],
        },
    )
    assert answer["resultant_y"] == [
        0,
        0,
        0,
        0,
        0,
        27,
        -135,
        270,
        -270,
        135,
        -27,
    ]


def test_special_circulant_matrix_invariants() -> None:
    generator = create_generator("msc15_special_matrix_v1")
    for difficulty in range(1, 11):
        problem = generator.generate(
            rng_for(derive_seed(51, generator.seed_scope, difficulty)),
            difficulty,
        )
        assert "scale" not in problem.structure_key
        assert "triple" not in problem.structure_key
        matrix = json.loads(problem.final_answer)["matrix"]
        mode = problem.problem_spec["inputs"]["mode"]
        expected_key = (
            f"special_matrix:mode={mode}:matrix="
            f"{json.dumps(matrix, sort_keys=True, separators=(',', ':'))}"
        )
        assert problem.structure_key == expected_key
        if mode == "tridiagonal":
            for block in problem.problem_spec["inputs"]["blocks"]:
                assert set(block).issubset({"kind", "value", "center", "offset", "off_diagonal"})

    answer = _derive(
        "msc15_special_matrix_verifier_v1",
        "special_matrix",
        {"mode": "circulant", "n": 2, "a": 3, "b": 1},
    )
    assert answer["matrix"] == [[3, 1], [1, 3]]
    assert answer["determinant"] == 8
    assert answer["trace"] == 6
    assert answer["charpoly"] == [1, -6, 8]
    assert answer["eigenvalues"] == [["2", 1], ["4", 1]]
    assert answer["inverse"] == [["3/8", "-1/8"], ["-1/8", "3/8"]]


def test_finite_group_invariants_and_marked_elements() -> None:
    cyclic = _derive(
        "msc20_finite_group_invariants_verifier_v1",
        "finite_group_invariants",
        {"mode": "cyclic", "n": 6, "marked_index": 1},
    )
    assert cyclic["group_order"] == 6
    assert cyclic["center_size"] == 6
    assert cyclic["conjugacy_class_count"] == 6
    assert cyclic["subgroup_count"] == 4
    assert cyclic["element_order_histogram"] == [[1, 1], [2, 1], [3, 2], [6, 2]]
    assert cyclic["marked_order"] == 6

    dihedral = _derive(
        "msc20_finite_group_invariants_verifier_v1",
        "finite_group_invariants",
        {"mode": "dihedral", "n": 3, "marked_index": 3},
    )
    assert dihedral["group_order"] == 6
    assert dihedral["center_size"] == 1
    assert dihedral["conjugacy_class_count"] == 3
    assert dihedral["subgroup_count"] == 6
    assert dihedral["marked_order"] == 2
    assert dihedral["marked_class_size"] == 3

    product = _derive(
        "msc20_finite_group_invariants_verifier_v1",
        "finite_group_invariants",
        {"mode": "direct_product", "m": 2, "n": 4, "marked_index": 1},
    )
    assert product["group_order"] == 8
    assert product["subgroup_count"] == 8
    assert product["element_order_histogram"] == [[1, 1], [2, 3], [4, 4]]
    assert product["marked_order"] == 4


def test_sturm_root_count_and_endpoints() -> None:
    answer = _derive(
        "msc26_sturm_root_count_verifier_v1",
        "sturm_root_count",
        {"coefficients": [1, 0, -1], "a": -2, "b": 2},
    )
    assert answer["root_count"] == 2
    assert answer["endpoint_values"] == ["-3", "-3"]
    assert answer["sign_variations_a"] - answer["sign_variations_b"] == 2


def test_bvp_polynomial_and_green_values() -> None:
    answer = _derive(
        "msc34_bvp_green_verifier_v1",
        "bvp_green",
        {
            "f": [2],
            "L": 4,
            "A": 0,
            "B": 0,
            "x_points": [2],
            "green_points": [[2, 1]],
        },
    )
    assert answer["y_coefficients"] == ["0", "4", "-1"]
    assert answer["y_values"] == ["4"]
    assert answer["green_values"] == ["1/2"]
    assert answer["green_integral_coefficients"] == ["0", "4", "-1"]


def test_wave_dalembert_polynomial_solution() -> None:
    answer = _derive(
        "msc35_wave_dalembert_verifier_v1",
        "wave_dalembert",
        {"f": [1], "g": [1], "c": 2, "x0": 3, "t0": 4},
    )
    assert answer["solution_terms"] == [
        ["1", [0, 0]],
        ["1", [0, 1]],
    ]
    assert answer["u_at"] == "5"
    assert answer["u_t_at"] == "1"
    assert answer["pde_residual_terms"] == []


def test_circle_geometry_and_point_line_distance() -> None:
    line_circle = _derive(
        "msc51_circle_geometry_verifier_v1",
        "circle_geometry",
        {"mode": "line_circle", "d": 3, "radius_sq": 25},
    )
    assert line_circle["intersections"] == [[3, -4], [3, 4]]
    assert line_circle["center_to_line_distance_sq"] == 9
    assert line_circle["intersection_count"] == 2

    circles = _derive(
        "msc51_circle_geometry_verifier_v1",
        "circle_geometry",
        {
            "mode": "circle_circle",
            "center1": [0, 0],
            "center2": [5, 0],
            "radius_sq1": 25,
            "radius_sq2": 50,
            "extra_point": [-4, 0],
        },
    )
    assert circles["intersections"] == [[0, -5], [0, 5]]
    assert circles["radical_axis"] == [1, 0, 0]
    assert circles["radical_axis_point_distance_sq"] == 16

    point_line = _derive(
        "msc51_circle_geometry_verifier_v1",
        "circle_geometry",
        {"mode": "point_line", "point": [1, 2], "line": [3, 4, -5]},
    )
    assert point_line["distance_squared"] == "36/25"


def test_gambler_ruin_fair_and_biased_walks() -> None:
    fair = _derive(
        "msc60_gambler_ruin_verifier_v1",
        "gambler_ruin",
        {"N": 10, "i": 3, "p": "1/2"},
    )
    assert fair == {
        "success_probability": "3/10",
        "ruin_probability": "7/10",
        "expected_steps": "21",
        "p_equals_half": True,
    }
    biased = _derive(
        "msc60_gambler_ruin_verifier_v1",
        "gambler_ruin",
        {"N": 10, "i": 2, "p": "1/5"},
    )
    assert biased["success_probability"] == "1/69905"
    assert biased["ruin_probability"] == "69904/69905"
    assert biased["expected_steps"] == "46600/13981"


def test_order_statistic_and_contingency_values() -> None:
    order = _derive(
        "msc62_distribution_contingency_verifier_v1",
        "distribution_contingency",
        {"mode": "order_statistics", "n": 2, "N": 2, "k": 1, "m": 1, "x": 2},
    )
    assert order["distribution_function_at_m"] == "3/4"
    assert order["kth_expectation"] == "5/4"
    assert order["kth_probability_mass"] == "1/4"

    contingency = _derive(
        "msc62_distribution_contingency_verifier_v1",
        "distribution_contingency",
        {"mode": "contingency", "observed": [[10, 20], [20, 10]]},
    )
    assert contingency["chi_square"] == "20/3"
    assert contingency["df"] == 1
    assert contingency["expected_counts"] == [["15", "15"], ["15", "15"]]


def test_composite_quadrature_and_signed_errors() -> None:
    answer = _derive(
        "msc65_quadrature_error_verifier_v1",
        "quadrature_error",
        {"coefficients": [0, 0, 1], "a": 0, "b": 1, "n": 2},
    )
    assert answer["trapezoid"] == "3/8"
    assert answer["simpson"] == "1/3"
    assert answer["true_integral"] == "1/3"
    assert answer["trapezoid_error"] == "1/24"
    assert answer["simpson_error"] == "0"
    assert answer["nodes"] == ["0", "1/2", "1"]


def test_iterative_solver_iterates_and_spectral_values() -> None:
    answer = _derive(
        "msc65_iterative_linear_solver_verifier_v1",
        "iterative_linear_solver",
        {
            "u": ["1/3"],
            "v": ["4/9"],
            "diagonal": [1, 3],
            "b": [-1, 2],
            "x0": [-2, 1],
            "iterations": 1,
        },
    )
    assert answer["jacobi_iterates"] == [["-11/9", "-5/9"]]
    assert answer["gauss_seidel_iterates"] == [["-5/6", "2/9"]]
    assert answer["jacobi_spectral_radius"] == "5/9"
    assert answer["gauss_seidel_spectral_radius"] == "2/9"
    assert answer["jacobi_frobenius_squared"] == "50/81"
    assert answer["gauss_seidel_frobenius_squared"] == "40/81"


def test_network_flow_value_cut_and_witness() -> None:
    answer = _derive(
        "msc90_network_flow_verifier_v1",
        "network_flow",
        {
            "n": 4,
            "source": 0,
            "sink": 3,
            "edges": [[0, 1, 1], [1, 2, 2], [2, 3, 3]],
        },
    )
    assert answer["max_flow"] == 1
    assert answer["min_cut_capacity"] == 1
    assert answer["min_cut_source_side"] == [0]
    assert answer["flow_edges"] == [[0, 1, 1], [1, 2, 1], [2, 3, 1]]


def test_modular_and_chebyshev_prompt_conventions() -> None:
    generator = create_generator("msc11_modular_sequence_v1")
    problem = generator.generate(
        rng_for(derive_seed(2, generator.seed_scope, 0)),
        1,
    )
    assert "x_n_mod is U_n mod m" in problem.problem
    assert "L_n_mod is V_n mod m" in problem.problem

    chebyshev_generator = create_generator("msc11_multiplicative_functions_v1")
    chebyshev = chebyshev_generator.generate(
        rng_for(derive_seed(2, chebyshev_generator.seed_scope, 0)),
        7,
    )
    assert "all primes with c_p > 0" in chebyshev.problem
    assert "ordered by increasing prime p" in chebyshev.problem
    sieve_step = json.loads(chebyshev.solution_steps[0])
    assert 2 in sieve_step["primes"]
    assert all(
        prime >= chebyshev.problem_spec["inputs"]["lower"]
        for prime in sieve_step["interval_primes"]
    )


def test_turan_graph_partition_and_invariants() -> None:
    answer = _derive(
        "msc05_turan_graph_verifier_v1",
        "turan_graph",
        {"n": 5, "r": 2, "vertex_order": [0, 1, 2, 3, 4]},
    )
    assert answer == {
        "parts": [[0, 2, 4], [1, 3]],
        "part_sizes": [3, 2],
        "edge_count": 6,
        "independence_number": 3,
        "clique_number": 2,
        "chromatic_number": 2,
    }


def test_big_rational_example_remains_exact() -> None:
    answer = _derive(
        "msc60_gambler_ruin_verifier_v1",
        "gambler_ruin",
        {"N": 100, "i": 50, "p": "1/2"},
    )
    assert answer["expected_steps"] == str(Fraction(50 * 50))
    assert answer["success_probability"] == "1/2"


def test_network_flow_accepts_alternate_maximum_witness() -> None:
    spec = {
        "spec_version": 1,
        "task_type": "network_flow",
        "inputs": {
            "n": 4,
            "source": 0,
            "sink": 3,
            "edges": [
                [0, 1, 2],
                [0, 2, 2],
                [1, 2, 1],
                [1, 3, 2],
                [2, 3, 3],
            ],
        },
    }
    verifier = create_verifier("msc90_network_flow_verifier_v1")
    canonical, steps = verifier.derive_solution(spec)
    alternate_witness = [
        [0, 1, 2],
        [0, 2, 2],
        [1, 2, 1],
        [1, 3, 1],
        [2, 3, 3],
    ]
    alternate_answer = {**canonical, "flow_edges": alternate_witness}
    alternate_step = json.dumps(
        {"step": "flow_witness", "value": alternate_witness},
        sort_keys=True,
        separators=(",", ":"),
    )
    problem = RawProblem(
        problem="Maximum flow with an alternate optimal witness.",
        final_answer="placeholder",
        answer_format="json",
        msc_codes=("90B10",),
        msc_primary="90",
        branch_name="operations_research_networks",
        difficulty=1,
        problem_spec=spec,
    )
    result = verifier.verify(
        problem,
        json.dumps(alternate_answer, sort_keys=True, separators=(",", ":")),
        (alternate_step, *steps[1:]),
    )
    assert result.passed, result.errors
    assert result.verification_level.value == "L3_STEPS_SYMBOLIC"


def test_network_flow_rejects_noninteger_witness_labels() -> None:
    from mathfactory.verifiers.network_flow_depth2 import _flow_checks

    edges = [[0, 1, 1], [1, 2, 1]]
    assert not _flow_checks(3, edges, [[False, 1, 1], [1, 2, 1]], 1)
    assert not _flow_checks(3, edges, [[0.0, 1, 1], [1, 2, 1]], 1)
    assert not _flow_checks(3, edges, [[0, 1.0, 1], [1, 2, 1]], 1)


def test_iterative_solver_rejects_oversized_block_parameters() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc65_iterative_linear_solver_verifier_v1",
            "iterative_linear_solver",
            {
                "u": ["1/2"],
                "v": ["1/1000"],
                "diagonal": [1, 1],
                "b": [1, 1],
                "x0": [0, 0],
                "iterations": 1,
            },
        )


def test_gambler_ruin_biased_walk_is_bounded_and_readable() -> None:
    generator = create_generator("msc60_gambler_ruin_v1")
    biased = None
    for index in range(40):
        problem = generator.generate(
            rng_for(derive_seed(3, generator.seed_scope, index)),
            10,
        )
        if problem.problem_spec["inputs"]["p"] != "1/2":
            biased = problem
            break
    assert biased is not None
    assert biased.problem_spec["inputs"]["N"] <= 18
    assert len(biased.final_answer) < 250
    with pytest.raises(CandidateParseError):
        _derive(
            "msc60_gambler_ruin_verifier_v1",
            "gambler_ruin",
            {"N": 19, "i": 5, "p": "1/5"},
        )


def _proportional_sequences(first: list[int], second: list[int]) -> bool:
    if len(first) != len(second):
        return False
    ratio: Fraction | None = None
    for left, right in zip(first, second, strict=True):
        if left == 0:
            if right != 0:
                return False
            continue
        if ratio is None:
            ratio = Fraction(right, left)
        elif right != ratio * left:
            return False
    return True


def test_resultant_generation_avoids_scalar_multiple_pairs() -> None:
    generator = create_generator("msc13_resultant_membership_v1")
    checked = 0
    for difficulty in range(1, 11):
        for index in range(30):
            problem = generator.generate(
                rng_for(derive_seed(44, generator.seed_scope, index)),
                difficulty,
            )
            values = problem.problem_spec["inputs"]
            if values["mode"] == "univariate":
                first = values["f"]
                second = values["g"]
            else:
                first = [value for row in values["f"] for value in row]
                second = [value for row in values["g"] for value in row]
                max_degree = min(4, 1 + difficulty // 3)
                x_degree = max(
                    column
                    for column in range(len(values["f"][0]))
                    if any(row[column] for row in values["f"])
                )
                y_degree = max(row for row in range(len(values["f"])) if any(values["f"][row]))
                assert x_degree <= max_degree
                assert y_degree <= max_degree
            assert not _proportional_sequences(first, second)
            checked += 1
    assert checked == 300


def test_order_statistics_use_multiple_draws_and_clean_wording() -> None:
    generator = create_generator("msc62_distribution_contingency_v1")
    word = create_generator("msc62_distribution_contingency_word_v1")
    found = 0
    for index in range(100):
        problem = generator.generate(
            rng_for(derive_seed(9, generator.seed_scope, index)),
            10,
        )
        if problem.problem_spec["inputs"]["mode"] != "order_statistics":
            continue
        found += 1
        assert problem.problem_spec["inputs"]["n"] >= 5
        word_problem = word.generate(
            rng_for(derive_seed(9, word.seed_scope, index)),
            10,
        )
        assert "1-th" not in word_problem.problem
        assert "2-th" not in word_problem.problem
        assert "3-th" not in word_problem.problem
        assert "order statistic X_(k) with k = " in word_problem.problem
    assert found > 0


def test_green_evaluation_points_are_interior() -> None:
    generator = create_generator("msc34_bvp_green_v1")
    for difficulty in range(1, 11):
        for index in range(10):
            problem = generator.generate(
                rng_for(derive_seed(10, generator.seed_scope, index)),
                difficulty,
            )
            values = problem.problem_spec["inputs"]
            length = values["L"]
            assert all(0 < point < length for point in values["x_points"])
            assert all(
                0 < x_value < length and 0 < s_value < length
                for x_value, s_value in values["green_points"]
            )


def test_point_line_prompt_renders_signs_cleanly() -> None:
    generator = create_generator("msc51_circle_geometry_v1")
    for index in range(100):
        problem = generator.generate(
            rng_for(derive_seed(11, generator.seed_scope, index)),
            10,
        )
        if problem.problem_spec["inputs"]["mode"] != "point_line":
            continue
        assert "+ -" not in problem.problem
        if problem.problem_spec["inputs"]["line"][1] < 0:
            assert " - " in problem.problem
            break
