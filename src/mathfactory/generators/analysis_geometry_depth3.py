from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_X = sp.Symbol("x")
_Y = sp.Symbol("y")

_MOBIUS_MATRIX_FIELDS = [
    "composition_matrix",
    "inverse_matrix",
    "fixed_points_T",
    "cross_ratio_before",
    "cross_ratio_after",
    "cross_ratio_preserved",
]
_PLANAR_MODES = ("saddle", "center", "node", "spiral")
_PLANAR_ANSWER_FIELDS = [
    "fixed_point",
    "trace",
    "determinant",
    "discriminant",
    "classification",
]
_ELLIPTIC_ANSWER_FIELDS = [
    "mode",
    "laplacian_terms",
    "residual_terms",
    "boundary_values",
    "u_at_points",
]

Matrix = list[list[Fraction]]
Terms = dict[tuple[int, int], Fraction]


def _matrix_text(matrix: Matrix) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _normalize_matrix(matrix: Matrix) -> Matrix:
    """Canonical primitive-integer representative of a nonzero matrix ray."""
    if any(len(row) != 2 for row in matrix) or len(matrix) != 2:
        raise ValueError("a Mobius matrix must be 2 by 2")
    if not any(value for row in matrix for value in row):
        raise ValueError("a Mobius matrix must be nonzero")
    denominator_lcm = 1
    for row in matrix:
        for value in row:
            denominator_lcm = math.lcm(denominator_lcm, value.denominator)
    integer_entries = [[int(value * denominator_lcm) for value in row] for row in matrix]
    common_divisor = 0
    for row in integer_entries:
        for value in row:
            common_divisor = math.gcd(common_divisor, abs(value))
    normalized = [[value // common_divisor for value in row] for row in integer_entries]
    first_nonzero = next(value for row in normalized for value in row if value)
    if first_nonzero < 0:
        normalized = [[-value for value in row] for row in normalized]
    return [[Fraction(value) for value in row] for row in normalized]


def _matrix_multiply(left: Matrix, right: Matrix) -> Matrix:
    return [
        [left[row][0] * right[0][column] + left[row][1] * right[1][column] for column in range(2)]
        for row in range(2)
    ]


def _matrix_adjugate(matrix: Matrix) -> Matrix:
    return [
        [matrix[1][1], -matrix[0][1]],
        [-matrix[1][0], matrix[0][0]],
    ]


def _matrix_determinant(matrix: Matrix) -> Fraction:
    return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]


def _mobius_apply(matrix: Matrix, point: Fraction) -> Fraction:
    numerator = matrix[0][0] * point + matrix[0][1]
    denominator = matrix[1][0] * point + matrix[1][1]
    if denominator == 0:
        raise ValueError("point is a pole of the Mobius map")
    return numerator / denominator


def _mobius_from_fixed_points(
    first_fixed: Fraction,
    second_fixed: Fraction,
    multiplier: Fraction,
) -> Matrix:
    if first_fixed == second_fixed:
        raise ValueError("fixed points must be distinct")
    if multiplier in (0, 1):
        raise ValueError("multiplier must give a nonidentity map with nonzero determinant")
    difference = first_fixed - second_fixed
    return [
        [
            (multiplier * first_fixed - second_fixed) / difference,
            first_fixed * second_fixed * (1 - multiplier) / difference,
        ],
        [
            (multiplier - 1) / difference,
            (first_fixed - multiplier * second_fixed) / difference,
        ],
    ]


def _rational_grid(
    numerator_bound: int,
    denominator_bound: int,
    *,
    nonzero: bool = False,
) -> list[Fraction]:
    values = {
        Fraction(numerator, denominator)
        for denominator in range(1, denominator_bound + 1)
        for numerator in range(-numerator_bound, numerator_bound + 1)
        if not (nonzero and numerator == 0)
    }
    return sorted(values)


def _cross_ratio(
    first: Fraction,
    second: Fraction,
    third: Fraction,
    fourth: Fraction,
) -> Fraction:
    numerator = (first - third) * (second - fourth)
    denominator = (first - fourth) * (second - third)
    if denominator == 0:
        raise ValueError("cross ratio has a zero denominator")
    return numerator / denominator


@register_generator
class MobiusTransformGenerator(L3SpecGenerator):
    generator_id = "msc30_mobius_transform_v1"
    verifier_id = "msc30_mobius_transform_verifier_v1"
    msc_codes = ("30C15",)
    msc_primary = "30"
    branch_name = "mobius_transformations"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc30_mobius_transform_family"
    seed_scope = "msc30_mobius_transform_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        numerator_bound = min(20, 6 + 2 * difficulty)
        denominator_bound = min(5, 1 + difficulty)
        map_values = _rational_grid(numerator_bound, denominator_bound)
        fixed_map_values = _rational_grid(4, 2)
        fixed_multiplier_values = [
            value for value in _rational_grid(2, 2) if value not in (Fraction(0), Fraction(1))
        ]

        first_fixed, second_fixed = rng.sample(fixed_map_values, 2)
        multiplier = rng.choice(fixed_multiplier_values)
        transform = _mobius_from_fixed_points(
            first_fixed,
            second_fixed,
            multiplier,
        )

        if rng.randrange(2):
            other_fixed, third_fixed = rng.sample(fixed_map_values, 2)
            other_multiplier = rng.choice(fixed_multiplier_values)
            other = _mobius_from_fixed_points(
                other_fixed,
                third_fixed,
                other_multiplier,
            )
        else:
            for _ in range(1000):
                other = [
                    [rng.choice(map_values), rng.choice(map_values)],
                    [rng.choice(map_values), rng.choice(map_values)],
                ]
                if _matrix_determinant(other) != 0:
                    break
            else:
                raise RuntimeError("failed to sample an invertible rational matrix")

        composition_raw = _matrix_multiply(transform, other)
        composition = _normalize_matrix(composition_raw)
        inverse = _normalize_matrix(_matrix_adjugate(composition_raw))

        point_bound = min(20, 5 + difficulty)
        point_denominator_bound = min(5, 1 + difficulty)
        point_candidates = _rational_grid(point_bound, point_denominator_bound)
        usable_points: list[Fraction] = []
        for point in point_candidates:
            try:
                _mobius_apply(transform, point)
                _mobius_apply(other, point)
                _mobius_apply(composition, point)
            except ValueError:
                continue
            usable_points.append(point)
        if len(usable_points) < 4:
            raise RuntimeError("not enough non-pole points for the cross ratio")
        points = rng.sample(usable_points, 4)
        transformed_points = [
            _mobius_apply(transform, _mobius_apply(other, point)) for point in points
        ]
        cross_ratio_before = _cross_ratio(*points)
        cross_ratio_after = _cross_ratio(*transformed_points)
        if cross_ratio_before != cross_ratio_after:
            raise RuntimeError("Mobius composition did not preserve the cross ratio")

        fixed_points = sorted((first_fixed, second_fixed))
        answer = {
            "composition_matrix": _matrix_text(composition),
            "inverse_matrix": _matrix_text(inverse),
            "fixed_points_T": [fraction_text(value) for value in fixed_points],
            "cross_ratio_before": fraction_text(cross_ratio_before),
            "cross_ratio_after": fraction_text(cross_ratio_after),
            "cross_ratio_preserved": True,
        }
        spec = {
            "spec_version": 1,
            "task_type": "mobius_transform",
            "inputs": {
                "T": _matrix_text(transform),
                "U": _matrix_text(other),
                "points": [fraction_text(value) for value in points],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_MOBIUS_MATRIX_FIELDS),
            },
        }
        steps = (
            step_text(
                "matrix_product",
                composition_matrix=answer["composition_matrix"],
            ),
            step_text("inverse_matrix", inverse_matrix=answer["inverse_matrix"]),
            step_text("fixed_points", fixed_points_T=answer["fixed_points_T"]),
            step_text(
                "cross_ratio",
                cross_ratio_before=answer["cross_ratio_before"],
                cross_ratio_after=answer["cross_ratio_after"],
                cross_ratio_preserved=True,
            ),
        )
        structure_key = (
            f"mobius_transform:T={json_answer(_matrix_text(_normalize_matrix(transform)))}"
            f":U={json_answer(_matrix_text(_normalize_matrix(other)))}"
            f":points={json_answer(spec['inputs']['points'])}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        intro = (
            "A conformal-mapping audit must certify two Mobius transformations "
            "and their action on four marked points. "
            if word
            else ""
        )
        return (
            f"{intro}A Mobius matrix M = [[a,b],[c,d]] represents the map "
            "M(z) = (a*z+b)/(c*z+d). Let T, U, and the four distinct rational "
            f"points z1,z2,z3,z4 be given by T = {values['T']}, "
            f"U = {values['U']}, and points = {values['points']} in the order "
            "[z1,z2,z3,z4]. Let C = T o U, meaning C(z) = T(U(z)), so its "
            "matrix is the ordinary matrix product T*U. inverse_matrix is the "
            "inverse of C. For a nonzero matrix M, normalize a matrix answer by "
            "clearing denominators, dividing by the gcd of the four integer "
            "entries, and multiplying by -1 if needed to make the first nonzero "
            "entry in row-major order positive. composition_matrix and "
            "inverse_matrix must use this primitive-integer normalization. "
            "fixed_points_T is the increasing list of the two rational fixed "
            "points of T. Define the cross ratio by CR(z1,z2,z3,z4) = "
            "(z1-z3)(z2-z4)/((z1-z4)(z2-z3)). cross_ratio_before is "
            "CR(z1,z2,z3,z4), and cross_ratio_after is "
            "CR(C(z1),C(z2),C(z3),C(z4)); cross_ratio_preserved states whether "
            "they are equal. Return a JSON object with keys "
            "composition_matrix, inverse_matrix, fixed_points_T, "
            "cross_ratio_before, cross_ratio_after, and "
            "cross_ratio_preserved. Matrix and point entries are exact rational "
            "strings."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class MobiusTransformWordProblemGenerator(MobiusTransformGenerator):
    generator_id = "msc30_mobius_transform_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)


def _planar_fixed_point(
    a_value: Fraction,
    b_value: Fraction,
    c_value: Fraction,
    d_value: Fraction,
    e_value: Fraction,
    f_value: Fraction,
) -> tuple[Fraction, Fraction, Fraction]:
    determinant = a_value * d_value - b_value * c_value
    if determinant == 0:
        raise ValueError("planar linearization must have nonzero determinant")
    x_value = (-e_value * d_value + b_value * f_value) / determinant
    y_value = (c_value * e_value - a_value * f_value) / determinant
    if (
        a_value * x_value + b_value * y_value + e_value != 0
        or c_value * x_value + d_value * y_value + f_value != 0
    ):
        raise RuntimeError("fixed-point solve failed")
    return x_value, y_value, determinant


def _classify_planar(
    trace: Fraction,
    determinant: Fraction,
    discriminant: Fraction,
) -> str:
    if determinant < 0:
        return "saddle"
    if determinant == 0:
        raise ValueError("degenerate determinant is outside this family")
    if trace == 0:
        return "center"
    stable = trace < 0
    if discriminant > 0:
        return "stable_node" if stable else "unstable_node"
    if discriminant < 0:
        return "stable_spiral" if stable else "unstable_spiral"
    return "degenerate_stable_node" if stable else "degenerate_unstable_node"


@register_generator
class PlanarOdeGenerator(L3SpecGenerator):
    generator_id = "msc34_planar_ode_v1"
    verifier_id = "msc34_planar_ode_verifier_v1"
    msc_codes = ("34C05",)
    msc_primary = "34"
    branch_name = "planar_ode_classification"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc34_planar_ode_family"
    seed_scope = "msc34_planar_ode_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = _PLANAR_MODES[difficulty % len(_PLANAR_MODES)]
        numerator_bound = min(70, 18 + 4 * difficulty)
        denominator_bound = min(10, 3 + difficulty // 2)
        values = _rational_grid(numerator_bound, denominator_bound)
        nonzero_values = [value for value in values if value != 0]

        if mode == "saddle":
            scale = rng.choice(nonzero_values)
            a_value = scale
            b_value = scale
            c_value = scale
            d_value = -scale
        elif mode == "center":
            positive_values = [value for value in values if value > 0]
            omega = rng.choice(positive_values)
            a_value = Fraction(0)
            b_value = omega
            c_value = Fraction(-1)
            d_value = Fraction(0)
        elif mode == "node":
            node_numerator_bound = min(24, 6 + 2 * difficulty)
            node_denominator = min(4, 2 + difficulty // 4)
            node_values = [
                Fraction(numerator, node_denominator)
                for numerator in range(-node_numerator_bound, node_numerator_bound + 1)
            ]
            positive_values = [value for value in node_values if value > 0]
            negative_values = [value for value in node_values if value < 0]
            choices = positive_values if rng.randrange(2) else negative_values
            first_rate = rng.choice(choices)
            second_rate = first_rate if rng.randrange(4) == 0 else rng.choice(choices)
            if first_rate == second_rate:
                # Conjugate a nontrivial Jordan block so repeated-rate nodes
                # are still coupled rather than diagonal scalar matrices.
                a_value = first_rate - 2
                b_value = Fraction(4)
                c_value = Fraction(-1)
                d_value = first_rate + 2
            else:
                # [[2,1],[1,1]] has determinant one. Conjugating the diagonal
                # rate matrix preserves T, D, and Delta while making both
                # off-diagonal entries nonzero.
                a_value = 2 * first_rate - second_rate
                b_value = 2 * (second_rate - first_rate)
                c_value = first_rate - second_rate
                d_value = -first_rate + 2 * second_rate
        else:
            a_value = rng.choice(nonzero_values)
            b_value = rng.choice(nonzero_values)
            c_value = -b_value
            d_value = a_value
        e_value = rng.choice(values)
        f_value = rng.choice(values)

        x_value, y_value, determinant = _planar_fixed_point(
            a_value,
            b_value,
            c_value,
            d_value,
            e_value,
            f_value,
        )
        trace = a_value + d_value
        discriminant = trace * trace - 4 * determinant
        classification = _classify_planar(trace, determinant, discriminant)
        expected_classes = {
            "saddle": {"saddle"},
            "center": {"center"},
            "node": {
                "stable_node",
                "unstable_node",
                "degenerate_stable_node",
                "degenerate_unstable_node",
            },
            "spiral": {"stable_spiral", "unstable_spiral"},
        }
        if classification not in expected_classes[mode]:
            raise RuntimeError("constructed planar mode has inconsistent classification")

        jacobian = [[a_value, b_value], [c_value, d_value]]
        fixed_point = [fraction_text(x_value), fraction_text(y_value)]
        answer = {
            "fixed_point": fixed_point,
            "trace": fraction_text(trace),
            "determinant": fraction_text(determinant),
            "discriminant": fraction_text(discriminant),
            "classification": classification,
        }
        spec = {
            "spec_version": 1,
            "task_type": "planar_ode",
            "inputs": {
                "mode": mode,
                "a": fraction_text(a_value),
                "b": fraction_text(b_value),
                "c": fraction_text(c_value),
                "d": fraction_text(d_value),
                "e": fraction_text(e_value),
                "f": fraction_text(f_value),
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_PLANAR_ANSWER_FIELDS),
            },
        }
        steps = (
            step_text("fixed_point", fixed_point=fixed_point),
            step_text("jacobian", jacobian=_matrix_text(jacobian)),
            step_text(
                "trace_determinant_discriminant",
                trace=answer["trace"],
                determinant=answer["determinant"],
                discriminant=answer["discriminant"],
            ),
            step_text("classification", classification=classification),
        )
        structure_key = (
            f"planar_ode:mode={mode}:a={fraction_text(a_value)}"
            f":b={fraction_text(b_value)}:c={fraction_text(c_value)}"
            f":d={fraction_text(d_value)}:e={fraction_text(e_value)}"
            f":f={fraction_text(f_value)}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        intro = "An affine planar dynamical system models two coupled rates. " if word else ""
        return (
            f"{intro}Consider x' = a*x + b*y + e and y' = c*x + d*y + f with "
            f"(a,b,c,d,e,f) = ({values['a']}, {values['b']}, {values['c']}, "
            f"{values['d']}, {values['e']}, {values['f']}). Let J = "
            "[[a,b],[c,d]], and let D = "
            "det(J), T = trace(J), and Delta = T^2 - 4*D. The fixed_point is "
            "the unique [x,y] with J*[x,y] + [e,f] = [0,0]. Classify using "
            "these exact rules: D < 0 gives saddle; when D > 0, T = 0 gives "
            "center; for T != 0, Delta > 0 gives stable_node when T < 0 and "
            "unstable_node when T > 0, Delta < 0 gives stable_spiral when "
            "T < 0 and unstable_spiral when T > 0, and Delta = 0 gives "
            "degenerate_stable_node when T < 0 and "
            "degenerate_unstable_node when T > 0. Return a JSON object with "
            "keys fixed_point ([x,y]), trace, determinant, discriminant, and "
            "classification. All coordinates and scalar invariants are exact "
            "rational strings."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class PlanarOdeWordProblemGenerator(PlanarOdeGenerator):
    generator_id = "msc34_planar_ode_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)


def _clean_terms(terms: Terms) -> Terms:
    return {powers: coefficient for powers, coefficient in terms.items() if coefficient}


def _add_terms(*term_maps: Terms) -> Terms:
    result: Terms = {}
    for term_map in term_maps:
        for powers, coefficient in term_map.items():
            result[powers] = result.get(powers, Fraction(0)) + coefficient
    return _clean_terms(result)


def _terms_json(terms: Terms) -> list[list[object]]:
    return [
        [fraction_text(terms[powers]), [powers[0], powers[1]]]
        for powers in sorted(terms)
        if terms[powers] != 0
    ]


def _fraction_from_sympy(value: sp.Expr) -> Fraction:
    exact = sp.Rational(value)
    return Fraction(int(exact.p), int(exact.q))


def _sympy_expression(terms: Terms) -> sp.Expr:
    expression = sp.Integer(0)
    for (x_power, y_power), coefficient in sorted(terms.items()):
        expression += sp.Rational(coefficient.numerator, coefficient.denominator) * (
            _X**x_power * _Y**y_power
        )
    return expression


def _sympy_laplacian(terms: Terms) -> Terms:
    polynomial = sp.Poly(_sympy_expression(terms), _X, _Y, domain=sp.QQ)
    laplacian = sp.Poly(
        sp.diff(polynomial.as_expr(), _X, 2) + sp.diff(polynomial.as_expr(), _Y, 2),
        _X,
        _Y,
        domain=sp.QQ,
    )
    return {
        (int(powers[0]), int(powers[1])): _fraction_from_sympy(coefficient)
        for powers, coefficient in laplacian.terms()
        if coefficient != 0
    }


def _sympy_evaluate(terms: Terms, x_value: int, y_value: int) -> Fraction:
    polynomial = sp.Poly(_sympy_expression(terms), _X, _Y, domain=sp.QQ)
    value = polynomial.as_expr().subs({_X: sp.Integer(x_value), _Y: sp.Integer(y_value)})
    return _fraction_from_sympy(value)


def _harmonic_basis(n_value: int, kind: str) -> Terms:
    terms: Terms = {}
    for y_power in range(n_value + 1):
        x_power = n_value - y_power
        if kind in ("real", "both") and y_power % 2 == 0:
            coefficient = math.comb(n_value, y_power) * (-1) ** (y_power // 2)
            terms[(x_power, y_power)] = Fraction(coefficient)
        if kind in ("imaginary", "both") and y_power % 2 == 1:
            coefficient = math.comb(n_value, y_power) * (-1) ** ((y_power - 1) // 2)
            terms[(x_power, y_power)] = Fraction(coefficient)
    return terms


def _max_binomial_coefficient(n_value: int) -> int:
    return max(math.comb(n_value, power) for power in range(n_value + 1))


def _max_laplacian_numerator_factor(degree: int) -> int:
    best = 0
    for x_power in range(degree - 1):
        for y_power in range(degree - 1 - x_power):
            factor = (x_power + 2) * (x_power + 1) + (y_power + 2) * (y_power + 1)
            best = max(best, factor)
    return max(1, best)


def _max_degree_for_difficulty(difficulty: int) -> int:
    return min(8, 1 + difficulty)


def _validate_generated_terms(terms: Terms, *, label: str) -> None:
    for (x_power, y_power), coefficient in terms.items():
        if x_power < 0 or y_power < 0 or x_power + y_power > 8:
            raise RuntimeError(f"{label} has an out-of-range power")
        if abs(coefficient.numerator) > 100 or coefficient.denominator > 100:
            raise RuntimeError(f"{label} has an out-of-range coefficient")


@register_generator
class EllipticPdeGenerator(L3SpecGenerator):
    generator_id = "msc35_elliptic_pde_v1"
    verifier_id = "msc35_elliptic_pde_verifier_v1"
    msc_codes = ("35J05",)
    msc_primary = "35"
    branch_name = "elliptic_polynomial_pde"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc35_elliptic_pde_family"
    seed_scope = "msc35_elliptic_pde_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = "harmonic" if difficulty % 2 else "poisson"
        max_degree = _max_degree_for_difficulty(difficulty)
        linear_bound = min(8, 2 + difficulty)
        constant_numerator_bound = min(30, 4 + 2 * difficulty)
        constant_denominator_bound = min(6, 1 + difficulty // 2)
        constant_values = _rational_grid(
            constant_numerator_bound,
            constant_denominator_bound,
        )

        if mode == "harmonic":
            basis_count = 1
            if difficulty >= 4 and max_degree >= 2 and rng.randrange(2):
                basis_count = 2
            degrees = rng.sample(range(1, max_degree + 1), basis_count)
            basis_terms: Terms = {}
            for degree in degrees:
                kind = rng.choice(("real", "imaginary", "both"))
                numerator_limit = max(
                    1,
                    70 // _max_binomial_coefficient(degree),
                )
                amplitude_numerator = rng.randint(1, numerator_limit)
                if rng.randrange(2):
                    amplitude_numerator = -amplitude_numerator
                amplitude = Fraction(
                    amplitude_numerator,
                    rng.randint(1, 3),
                )
                basis_terms = _add_terms(
                    basis_terms,
                    {
                        powers: amplitude * coefficient
                        for powers, coefficient in _harmonic_basis(degree, kind).items()
                    },
                )
            linear_terms: Terms = {}
            for powers, variable_bound in (
                ((1, 0), linear_bound),
                ((0, 1), linear_bound),
            ):
                linear_terms[powers] = Fraction(rng.randint(-variable_bound, variable_bound))
            constant_terms = {(0, 0): rng.choice(constant_values)}
            u_terms = _add_terms(basis_terms, linear_terms, constant_terms)
            laplacian = _sympy_laplacian(u_terms)
            if laplacian:
                raise RuntimeError("harmonic construction has nonzero Laplacian")
            f_terms: Terms = {}
        else:
            monomials = [
                (x_power, y_power)
                for total_degree in range(max_degree + 1)
                for x_power in range(total_degree + 1)
                for y_power in [total_degree - x_power]
            ]
            high_monomials = [
                powers
                for powers in monomials
                if sum(powers) >= 2 and (powers[0] >= 2 or powers[1] >= 2)
            ]
            term_count = min(len(monomials), 2 + difficulty // 3)
            chosen = [rng.choice(high_monomials)]
            remaining = [powers for powers in monomials if powers != chosen[0]]
            chosen.extend(rng.sample(remaining, term_count - 1))
            numerator_limit = max(
                1,
                100 // _max_laplacian_numerator_factor(max_degree),
            )
            denominator = rng.randint(1, min(6, 1 + difficulty // 2))
            for _ in range(100):
                u_terms = {}
                for powers in chosen:
                    numerator = rng.randint(1, numerator_limit)
                    if rng.randrange(2):
                        numerator = -numerator
                    u_terms[powers] = Fraction(numerator, denominator)
                laplacian = _sympy_laplacian(u_terms)
                if laplacian:
                    break
            else:
                u_terms = {(2, 0): Fraction(1, denominator)}
                laplacian = _sympy_laplacian(u_terms)
            if not laplacian:
                raise RuntimeError("Poisson construction must have nonzero source")
            f_terms = dict(laplacian)

        _validate_generated_terms(u_terms, label="u")
        _validate_generated_terms(f_terms, label="f")
        residual = _add_terms(
            laplacian,
            {powers: -coefficient for powers, coefficient in f_terms.items()},
        )
        if residual:
            raise RuntimeError("constructed polynomial has nonzero PDE residual")

        rectangle_bound = min(12, 2 + difficulty)
        length_x = rng.randint(1, rectangle_bound)
        length_y = rng.randint(1, rectangle_bound)
        boundary_candidates = [
            (x_value, y_value)
            for x_value in range(length_x + 1)
            for y_value in range(length_y + 1)
            if x_value in (0, length_x) or y_value in (0, length_y)
        ]
        point_candidates = [
            (x_value, y_value) for x_value in range(length_x + 1) for y_value in range(length_y + 1)
        ]
        boundary_count = min(6, 2 + difficulty // 3, len(boundary_candidates))
        point_count = min(5, 1 + difficulty // 3, len(point_candidates))
        boundary_points = rng.sample(boundary_candidates, boundary_count)
        points = rng.sample(point_candidates, point_count)
        boundary_values = [
            fraction_text(_sympy_evaluate(u_terms, x_value, y_value))
            for x_value, y_value in boundary_points
        ]
        u_at_points = [
            fraction_text(_sympy_evaluate(u_terms, x_value, y_value)) for x_value, y_value in points
        ]

        answer = {
            "mode": mode,
            "laplacian_terms": _terms_json(laplacian),
            "residual_terms": _terms_json(residual),
            "boundary_values": boundary_values,
            "u_at_points": u_at_points,
        }
        spec = {
            "spec_version": 1,
            "task_type": "elliptic_pde",
            "inputs": {
                "mode": mode,
                "u_terms": _terms_json(u_terms),
                "f_terms": _terms_json(f_terms),
                "Lx": length_x,
                "Ly": length_y,
                "boundary_points": [list(point) for point in boundary_points],
                "points": [list(point) for point in points],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": list(_ELLIPTIC_ANSWER_FIELDS),
            },
        }
        steps = (
            step_text("laplacian", laplacian_terms=answer["laplacian_terms"]),
            step_text("residual", residual_terms=answer["residual_terms"]),
            step_text(
                "boundary_evaluations",
                boundary_values=boundary_values,
                u_at_points=u_at_points,
            ),
        )
        structure_key = (
            f"elliptic_pde:mode={mode}:u={json_answer(spec['inputs']['u_terms'])}"
            f":f={json_answer(spec['inputs']['f_terms'])}"
            f":L={length_x}x{length_y}"
            f":boundary={json_answer(spec['inputs']['boundary_points'])}"
            f":points={json_answer(spec['inputs']['points'])}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _prompt(values: dict[str, Any], *, word: bool) -> str:
        intro = (
            "A steady-state rectangular membrane calculation requires an exact "
            "polynomial residual certificate. "
            if word
            else ""
        )
        return (
            f"{intro}Write a polynomial as a list of [coefficient,[x_power,"
            "y_power]] terms, meaning coefficient*x^x_power*y^y_power. Omit "
            "zero terms, sort lexicographically by (x_power,y_power), and use "
            "exact rational strings for coefficients. On the rectangle "
            f"[0,{values['Lx']}] x [0,{values['Ly']}], consider mode "
            f"{values['mode']} with u_terms = {values['u_terms']} and f_terms = "
            f"{values['f_terms']}. In harmonic mode the equation is "
            "Delta*u = 0 with f = 0; in poisson mode the equation is "
            "Delta*u = f, where Delta*u = u_xx + u_yy. Compute laplacian_terms "
            "for Delta*u, residual_terms for Delta*u - f (the empty list when "
            "the equation holds), boundary_values for u at "
            f"{values['boundary_points']} in the listed order, and "
            f"u_at_points for u at {values['points']} in the listed order. "
            "Return a JSON object with keys mode, laplacian_terms, "
            "residual_terms, boundary_values, and u_at_points. The mode value "
            "must be the given mode string."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=False)


@register_generator
class EllipticPdeWordProblemGenerator(EllipticPdeGenerator):
    generator_id = "msc35_elliptic_pde_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return self._prompt(spec["inputs"], word=True)
