from __future__ import annotations

from fractions import Fraction
from typing import Any

from mathfactory.registry import create_verifier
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


def test_modular_exponent_trace_and_miller_rabin_witness() -> None:
    answer = _derive(
        "msc11_modular_exponent_verifier_v1",
        "modular_exponent",
        {"n": 95, "a": 86, "e": 4, "witness_bases": [89]},
    )
    assert answer["power"] == 6
    assert answer["decomposition"] == [1, 47]
    assert answer["square_multiply_trace"] == [
        {"bit": 1, "after_square": 1, "result": 86},
        {"bit": 0, "after_square": 81, "result": 81},
        {"bit": 0, "after_square": 6, "result": 6},
    ]
    assert answer["witness_checks"] == [
        {
            "base": 89,
            "initial_x": 59,
            "passes": False,
            "is_strong_pseudoprime": False,
            "failure_step": 0,
        }
    ]


def test_lagrange_interpolation_coefficients_and_evaluation() -> None:
    answer = _derive(
        "msc13_polynomial_interpolation_verifier_v1",
        "polynomial_interpolation",
        {
            "points": [["5/4", "9/2"], [2, "-10/3"]],
            "query_points": [7],
        },
    )
    assert answer == {
        "coefficients": ["158/9", "-94/9"],
        "degree": 1,
        "evaluations": ["-500/9"],
        "residuals": ["0", "0"],
    }


def test_cyclic_module_generator_order_and_endomorphism_sizes() -> None:
    answer = _derive(
        "msc16_cyclic_module_verifier_v1",
        "cyclic_module",
        {"n": 12, "a": 4, "k": 6},
    )
    assert answer == {
        "submodule_generated_by_a": [0, 4, 8],
        "element_order": 3,
        "quotient_size": 4,
        "kernel_size": 6,
        "image_size": 2,
        "rank_nullity_holds": True,
    }


def test_affine_group_composition_inverse_order_and_action() -> None:
    answer = _derive(
        "msc20_affine_group_verifier_v1",
        "affine_group",
        {"n": 6, "a": 5, "b": 3, "c": 1, "d": 3, "points": [3]},
    )
    assert answer == {
        "composition": [5, 0],
        "inverse": [5, 3],
        "multiplicative_order": 2,
        "action_on_points": [0],
    }


def test_taylor_hessian_strict_minimum() -> None:
    answer = _derive(
        "msc26_taylor_hessian_verifier_v1",
        "taylor_hessian",
        {
            "critical_point": [1, 1],
            "terms": [
                [4, [0, 0]],
                [-2, [0, 1]],
                [1, [0, 2]],
                [-2, [1, 0]],
                [1, [2, 0]],
            ],
        },
    )
    assert answer == {
        "gradient": ["0", "0"],
        "hessian": [["2", "0"], ["0", "2"]],
        "determinant": "4",
        "trace": "4",
        "classification": "strict_local_min",
        "is_critical": True,
    }


def test_measure_preserving_preimage_and_birkhoff_average() -> None:
    answer = _derive(
        "msc28_measure_preserving_verifier_v1",
        "measure_preserving_map",
        {
            "states": ["s0", "s1", "s2", "s3"],
            "weights": [2, 2, 2, 2],
            "T": [1, 3, 0, 2],
            "events": [[3]],
            "time_event": 0,
            "start": 1,
            "orbit_steps": 3,
        },
    )
    assert answer == {
        "invariance_checks": [
            {
                "event": 0,
                "preimage": [1],
                "measure_event": "1/4",
                "measure_preimage": "1/4",
                "holds": True,
            }
        ],
        "orbit": ["s1", "s3", "s2", "s0"],
        "space_average": "1/4",
        "time_average": "1/4",
        "birkhoff_difference": "0",
        "birkhoff_holds": True,
    }


def test_delay_equation_method_of_steps() -> None:
    answer = _derive(
        "msc34_delay_equation_verifier_v1",
        "delay_differential_equation",
        {
            "a": -2,
            "tau": 2,
            "phi": [0, 1],
            "f": [2],
            "degree_bound": 3,
            "evaluation_points": [3, -2],
        },
    )
    assert answer["interval_0"] == [["6", [1]], ["-1", [2]]]
    assert answer["interval_1"] == [
        ["8", [0]],
        ["2", [1]],
        ["-6", [2]],
        ["2/3", [3]],
    ]
    assert answer["continuity_at_0"] == "0"
    assert answer["continuity_at_tau"] == "0"
    assert answer["residual_0"] == []
    assert answer["residual_1"] == []
    assert answer["evaluations"] == ["14/3", "-2"]


def test_cesaro_means_and_periodic_limit() -> None:
    answer = _derive(
        "msc40_cesaro_mean_verifier_v1",
        "cesaro_summability",
        {"period_values": [1, -1], "n_terms": 4},
    )
    assert answer["partial_sums"] == ["1", "0", "1", "0", "1"]
    assert answer["cesaro_means"] == ["1", "1/2", "2/3", "1/2", "3/5"]
    assert answer["cesaro_limit"] == "1/2"
    assert answer["limit_identity"] == "lim sigma_n = 1/2"


def test_cesaro_means_converge_to_partial_sum_period_mean() -> None:
    answer = _derive(
        "msc40_cesaro_mean_verifier_v1",
        "cesaro_summability",
        {"period_values": [1, -1], "n_terms": 6},
    )
    assert answer["partial_sums"] == ["1", "0", "1", "0", "1", "0", "1"]
    assert answer["cesaro_means"] == [
        "1",
        "1/2",
        "2/3",
        "1/2",
        "3/5",
        "1/2",
        "4/7",
    ]
    assert answer["cesaro_limit"] == "1/2"
    even_errors = [
        abs(Fraction(answer["cesaro_means"][index]) - Fraction(1, 2)) for index in (0, 2, 4, 6)
    ]
    assert even_errors == sorted(even_errors, reverse=True)
    assert even_errors[-1] < even_errors[0]

    try:
        _derive(
            "msc40_cesaro_mean_verifier_v1",
            "cesaro_summability",
            {"period_values": [1, 1], "n_terms": 3},
        )
    except CandidateParseError:
        pass
    else:
        raise AssertionError("nonzero period sum must be rejected")


def test_fourier_modes_inner_product_and_parseval() -> None:
    answer = _derive(
        "msc42_fourier_series_2d_verifier_v1",
        "fourier_series_2d",
        {
            "terms_f": [[-2, [1, 1]], [1, [0, -1]]],
            "terms_g": [[-1, [-1, 0]], [-2, [0, -1]]],
        },
    )
    assert answer == {
        "coefficients_f": [["1", [0, -1]], ["-2", [1, 1]]],
        "coefficients_g": [["-1", [-1, 0]], ["-2", [0, -1]]],
        "inner_product": "-2",
        "energy_f": "5",
        "energy_g": "5",
        "parseval_energy": "5",
        "parseval_holds": True,
    }


def test_special_operator_adjoint_commutator_and_projection() -> None:
    answer = _derive(
        "msc47_linear_operator_verifier_v1",
        "special_linear_operator",
        {
            "A": [[-2, 1], [1, 2]],
            "P": [[1, -1], [0, 0]],
            "test_vectors": [[1, 1]],
        },
    )
    assert answer == {
        "adjoint_A": [["-2", "1"], ["1", "2"]],
        "commutator": [["0", "0"], ["0", "0"]],
        "normal": True,
        "idempotent_defect": [["0", "0"], ["0", "0"]],
        "symmetry_defect": [["0", "-1"], ["1", "0"]],
        "is_orthogonal_projection": False,
        "projected_vectors": [["0", "0"]],
    }


def test_projective_plane_cross_products_and_size() -> None:
    answer = _derive(
        "msc51_projective_plane_verifier_v1",
        "projective_plane",
        {
            "p": 3,
            "P": [1, 1, 0],
            "Q": [0, 2, 2],
            "l1": [2, 0, 2],
            "l2": [1, 1, 0],
        },
    )
    assert answer == {
        "point_p_canonical": [1, 1, 0],
        "point_q_canonical": [0, 1, 1],
        "line_through_pq": [1, 2, 1],
        "line_intersection": [1, 2, 2],
        "line_through_pq_contains_p": True,
        "line_through_pq_contains_q": True,
        "p_on_l1": False,
        "q_on_l1": False,
        "collinearity_holds": True,
        "plane_size": 13,
    }


def test_finite_metric_invariants_and_balls() -> None:
    answer = _derive(
        "msc54_finite_metric_verifier_v1",
        "finite_metric_space",
        {
            "distance_matrix": [[0, 3, 5], [3, 0, 2], [5, 2, 0]],
            "open_ball_queries": [[1, 6]],
            "closed_ball_queries": [[1, 4]],
        },
    )
    assert answer == {
        "symmetry": True,
        "zero_diagonal": True,
        "nonnegative": True,
        "triangle_inequality": True,
        "metric_valid": True,
        "diameter": "5",
        "eccentricities": ["5", "3", "5"],
        "radius": "3",
        "center_set": [1],
        "open_balls": [[0, 1, 2]],
        "closed_balls": [[0, 1, 2]],
    }


def test_elliptic_finite_difference_solution_and_residual() -> None:
    answer = _derive(
        "msc65_elliptic_fd_verifier_v1",
        "elliptic_finite_difference",
        {
            "n": 2,
            "h": 1,
            "boundary_values": [
                [1, 1, 0, -1],
                [-1, 0, 0, 1],
                [0, 0, 0, -2],
                [1, 2, -2, -2],
            ],
            "source": [[1, -2], [2, -2]],
        },
    )
    assert answer["solution"] == [
        ["-1/8", "5/8"],
        ["-1/8", "-3/8"],
    ]
    assert answer["stencil_residuals"] == [["1", "-2"], ["2", "-2"]]
    assert answer["source_residuals"] == [["0", "0"], ["0", "0"]]
    assert answer["max_residual_zero"] is True
    assert answer["dirichlet_holds"] is True


def test_hamiltonian_equations_and_poisson_brackets() -> None:
    answer = _derive(
        "msc70_hamiltonian_poisson_verifier_v1",
        "hamiltonian_poisson",
        {
            "H": [[-1, [0, 1]], [-2, [1, 0]]],
            "F": [[-1, [0, 0]], [-2, [1, 0]]],
            "G": [[-1, [0, 0]], [1, [0, 1]]],
            "phase_point": [0, 0],
        },
    )
    assert answer["canonical_equations"] == {
        "q_dot": [["-1", [0, 0]]],
        "p_dot": [["2", [0, 0]]],
    }
    assert answer["poisson_FG"] == [["-2", [0, 0]]]
    assert answer["poisson_FH"] == [["2", [0, 0]]]
    assert answer["conserved"] is False
    assert answer["evaluations"] == {
        "F": "-1",
        "G": "-1",
        "H": "0",
        "poisson_FG": "-2",
    }


def test_quantum_perturbation_first_and_second_order_shifts() -> None:
    answer = _derive(
        "msc81_quantum_perturbation_verifier_v1",
        "quantum_perturbation",
        {
            "diagonal_energies": [-1, 0],
            "V": [[0, -1], [-1, 1]],
            "target": 1,
        },
    )
    assert answer == {
        "first_order_shift": "1",
        "second_order_terms": [
            {
                "m": 0,
                "energy_difference": "1",
                "numerator": "1",
                "term": "1",
            }
        ],
        "second_order_shift": "1",
        "total_shift": "2",
    }
