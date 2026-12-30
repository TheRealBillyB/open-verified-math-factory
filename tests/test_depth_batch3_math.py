from __future__ import annotations

from typing import Any

import pytest

from mathfactory.registry import create_verifier
from mathfactory.verification import CandidateParseError
from mathfactory.verifiers.wave2_common import fraction_value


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


def test_finite_model_quantifiers_and_witness_counts() -> None:
    with pytest.raises(CandidateParseError):
        fraction_value("1e100000000", label="candidate")
    with pytest.raises(CandidateParseError):
        fraction_value("9" * 10_001, label="candidate")

    relation = [[0, 0], [0, 1], [1, 0]]
    all_exists = _derive(
        "msc03_finite_model_verifier_v1",
        "finite_model",
        {"n": 2, "formula": "all_exists", "relation": relation},
    )
    assert all_exists == {
        "formula": "all_exists",
        "truth": True,
        "witness_count": 2,
        "witnesses": [0, 0],
    }
    exists_forall = _derive(
        "msc03_finite_model_verifier_v1",
        "finite_model",
        {"n": 2, "formula": "exists_forall", "relation": relation},
    )
    assert exists_forall["witness_count"] == 1
    assert exists_forall["witnesses"] == [0]
    all_unique = _derive(
        "msc03_finite_model_verifier_v1",
        "finite_model",
        {"n": 2, "formula": "all_unique", "relation": [[0, 0], [1, 1]]},
    )
    assert all_unique["truth"] is True
    assert all_unique["witnesses"] == [[0, 0], [1, 1]]


def test_boolean_lattice_atoms_complements_and_laws() -> None:
    with pytest.raises(CandidateParseError):
        _derive(
            "msc06_finite_lattice_verifier_v1",
            "finite_lattice",
            {
                "mode": "boolean",
                "elements": [0, 1],
                "order_pairs": [[["x"], 1], [0, 1], [0, 0], [1, 1]],
            },
        )
    elements = [0, 1, 2, 3]
    order_pairs = [[a, b] for a in elements for b in elements if a & b == a]
    answer = _derive(
        "msc06_finite_lattice_verifier_v1",
        "finite_lattice",
        {"mode": "boolean", "elements": elements, "order_pairs": order_pairs},
    )
    assert answer["atoms"] == [1, 2]
    assert answer["join_irreducibles"] == [1, 2]
    assert answer["complements"] == [[0, 3], [1, 2]]
    assert answer["modular"] is True
    assert answer["distributive"] is True
    assert answer["join_table"][1][2] == 3
    assert answer["meet_table"][1][2] == 0


def test_smith_invariant_factors_and_unimodularity() -> None:
    answer = _derive(
        "msc11_smith_normal_form_verifier_v1",
        "smith_normal_form",
        {"m": 2, "n": 2, "matrix": [[2, 0], [0, 3]]},
    )
    assert answer["determinantal_divisors"] == [1, 6]
    assert answer["invariant_factors"] == [1, 6]
    assert answer["smith_diagonal"] == [[1, 0], [0, 6]]
    assert answer["determinant"] == 6
    assert answer["is_unimodular"] is False
    unimodular = _derive(
        "msc11_smith_normal_form_verifier_v1",
        "smith_normal_form",
        {"m": 2, "n": 2, "matrix": [[1, 1], [0, 1]]},
    )
    assert unimodular["determinant"] == 1
    assert unimodular["is_unimodular"] is True
    assert unimodular["invariant_factors"] == [1, 1]


def test_elliptic_curve_points_and_scalar_multiplication() -> None:
    answer = _derive(
        "msc11_elliptic_curve_verifier_v1",
        "elliptic_curve",
        {"p": 5, "a": 0, "b": 1, "P": [0, 1], "k": 2},
    )
    assert answer["point_count"] == 6
    assert answer["points"] == [[0, 1], [0, 4], [2, 2], [2, 3], [4, 0], None]
    assert answer["scalar_multiple"] == [0, 4]
    assert answer["hasse_holds"] is True


def test_quadratic_and_biquadratic_field_arithmetic() -> None:
    rational = _derive(
        "msc12_field_extension_verifier_v1",
        "field_extension",
        {"mode": "quadratic", "d": 2, "coefficients": ["1", "0"]},
    )
    assert rational["degree"] == 1
    assert rational["minimal_polynomial"] == ["-1", "1"]
    assert rational["trace"] == "2"
    assert rational["norm"] == "1"
    assert rational["inverse_coordinates"] == ["1", "0"]

    quadratic = _derive(
        "msc12_field_extension_verifier_v1",
        "field_extension",
        {"mode": "quadratic", "d": 2, "coefficients": ["1", "1"]},
    )
    assert quadratic["degree"] == 2
    assert quadratic["minimal_polynomial"] == ["-1", "-2", "1"]
    assert quadratic["trace"] == "2"
    assert quadratic["norm"] == "-1"
    assert quadratic["inverse_coordinates"] == ["-1", "1"]

    biquadratic = _derive(
        "msc12_field_extension_verifier_v1",
        "field_extension",
        {
            "mode": "biquadratic",
            "d1": 2,
            "d2": 3,
            "coefficients": ["0", "1", "1", "0"],
        },
    )
    assert biquadratic["degree"] == 4
    assert biquadratic["minimal_polynomial"] == ["1", "0", "-10", "0", "1"]
    assert biquadratic["trace"] == "0"
    assert biquadratic["norm"] == "1"
    assert biquadratic["inverse_coordinates"] == ["0", "-1", "1", "0"]


def test_curve_intersections_and_bezout_degrees() -> None:
    line_conic = _derive(
        "msc14_curve_intersection_verifier_v1",
        "curve_intersection",
        {"mode": "line_conic", "A": 3, "x1": -3, "x2": -2, "m": 5, "c": 0},
    )
    assert line_conic["intersections"] == [[-3, -15], [-2, -10]]
    assert line_conic["multiplicities"] == [1, 1]
    assert line_conic["bezout_degree"] == 2
    assert line_conic["remaining_degree"] == 0
    cubic = _derive(
        "msc14_curve_intersection_verifier_v1",
        "curve_intersection",
        {"mode": "cubic_line", "A": -5, "x1": -5, "x2": -1, "x3": 1, "m": 9, "c": 1},
    )
    assert cubic["intersections"] == [[-5, -44], [-1, -8], [1, 10]]
    assert cubic["sum_affine_multiplicities"] == 3
    assert cubic["bezout_degree"] == 3


def test_character_values_norm_and_decomposition() -> None:
    answer = _derive(
        "msc20_character_theory_verifier_v1",
        "character_theory",
        {"mode": "permutation_character", "group": "C4", "n": 4, "pi": [0, 1, 3, 2]},
    )
    assert answer["character_values"] == [4, 2, 4, 2]
    assert answer["norm"] == 10
    assert answer["decomposition"] == [["chi_0", 3], ["chi_2", 1]]
    assert answer["is_irreducible"] is False


def test_mobius_composition_fixed_points_and_cross_ratio() -> None:
    answer = _derive(
        "msc30_mobius_transform_verifier_v1",
        "mobius_transform",
        {
            "T": [["-1/3", "-2/3"], ["-4/3", "1/3"]],
            "U": [["-5/2", "-6"], ["7", "6"]],
            "points": ["3", "1/2", "6", "5/2"],
        },
    )
    assert answer["composition_matrix"] == [["23", "12"], ["-34", "-60"]]
    assert answer["inverse_matrix"] == [["60", "12"], ["-34", "-23"]]
    assert answer["fixed_points_T"] == ["-1/2", "1"]
    assert answer["cross_ratio_before"] == "-24/11"
    assert answer["cross_ratio_after"] == "-24/11"
    assert answer["cross_ratio_preserved"] is True


def test_planar_ode_fixed_point_and_classification() -> None:
    answer = _derive(
        "msc34_planar_ode_verifier_v1",
        "planar_ode",
        {
            "mode": "center",
            "a": "0",
            "b": "7/3",
            "c": "-1",
            "d": "0",
            "e": "2",
            "f": "-4",
        },
    )
    assert answer == {
        "fixed_point": ["-4", "-6/7"],
        "trace": "0",
        "determinant": "7/3",
        "discriminant": "-28/3",
        "classification": "center",
    }


def test_elliptic_pde_laplacian_residual_and_boundary() -> None:
    answer = _derive(
        "msc35_elliptic_pde_verifier_v1",
        "elliptic_pde",
        {
            "mode": "harmonic",
            "u_terms": [["4", [0, 0]], ["-3", [0, 1]], ["-13", [1, 0]]],
            "f_terms": [],
            "Lx": 2,
            "Ly": 3,
            "boundary_points": [[0, 0], [1, 3]],
            "points": [[1, 0]],
        },
    )
    assert answer["laplacian_terms"] == []
    assert answer["residual_terms"] == []
    assert answer["boundary_values"] == ["4", "-18"]
    assert answer["u_at_points"] == ["-9"]


def test_haar_transform_reconstruction_and_parseval() -> None:
    answer = _derive(
        "msc42_haar_wavelet_verifier_v1",
        "haar_wavelet",
        {"vector": [-1, 3]},
    )
    assert answer["levels"] == [["-2"]]
    assert answer["approximation"] == "1"
    assert answer["reconstructed"] == ["-1", "3"]
    assert answer["original_energy"] == "10"
    assert answer["weighted_transform_energy"] == "10"
    assert answer["parseval_holds"] is True


def test_lattice_polytope_pick_and_ehrhart() -> None:
    triangle = _derive(
        "msc52_lattice_polytope_verifier_v1",
        "lattice_polytope",
        {"mode": "right_triangle", "base": 4, "height": 6},
    )
    assert triangle["twice_area"] == 24
    assert triangle["boundary_lattice_count"] == 12
    assert triangle["interior_lattice_count"] == 7
    assert triangle["ehrhart_counts"] == [19, 61, 127]
    rectangle = _derive(
        "msc52_lattice_polytope_verifier_v1",
        "lattice_polytope",
        {"mode": "rectangle", "width": 7, "height": 9},
    )
    assert rectangle["twice_area"] == 126
    assert rectangle["boundary_lattice_count"] == 32
    assert rectangle["interior_lattice_count"] == 48
    assert rectangle["ehrhart_counts"] == [80, 285, 616]


def test_riemannian_metric_and_christoffel_symbols() -> None:
    answer = _derive(
        "msc53_riemannian_metric_verifier_v1",
        "riemannian_metric",
        {
            "mode": "diagonal",
            "point": [2, -4],
            "E_terms": [[1, [0, 0]]],
            "G_terms": [[1, [0, 0]], [1, [0, 2]]],
        },
    )
    assert answer["metric"] == [["1", "0"], ["0", "17"]]
    assert answer["inverse_metric"] == [["1", "0"], ["0", "1/17"]]
    assert answer["christoffel_first"] == [["0", "0"], ["0", "0"]]
    assert answer["christoffel_second"] == [
        ["0", "0"],
        ["0", "-4/17"],
    ]


def test_multivariate_mean_covariance_and_correlation() -> None:
    answer = _derive(
        "msc62_multivariate_stats_verifier_v1",
        "multivariate_statistics",
        {
            "n": 3,
            "d": 2,
            "observations": [[0, 0], [1, 1], [2, 2]],
        },
    )
    assert answer["mean_vector"] == ["1", "1"]
    assert answer["covariance_matrix"] == [["1", "1"], ["1", "1"]]
    assert answer["r_squared_matrix"] == [["1", "1"], ["1", "1"]]
    assert answer["total_variance"] == "2"


def test_numerical_ode_trajectories_and_global_error() -> None:
    answer = _derive(
        "msc65_numerical_ode_verifier_v1",
        "numerical_ode",
        {"q_coefficients": [-2, -3], "a": -1, "h": "1", "n": 2},
    )
    assert answer["b_coefficients"] == [-5, -3]
    assert answer["euler_trajectory"] == ["-2", "-5", "-8"]
    assert answer["heun_trajectory"] == ["-2", "-5", "-8"]
    assert answer["exact_trajectory"] == ["-2", "-5", "-8"]
    assert answer["euler_global_error"] == "0"
    assert answer["heun_global_error"] == "0"
    nonlinear = _derive(
        "msc65_numerical_ode_verifier_v1",
        "numerical_ode",
        {"q_coefficients": [0, 0, 1], "a": 1, "h": "1/2", "n": 1},
    )
    assert nonlinear["exact_trajectory"][-1] == "1/4"
    assert nonlinear["euler_global_error"] != "0"
    assert nonlinear["heun_global_error"] != "0"
