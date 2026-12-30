from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_X = sp.Symbol("x")
_Y = sp.Symbol("y")

MAX_EXACT_PART = 100
MAX_POLYNOMIAL_TERMS = 64
MAX_POLYNOMIAL_DEGREE = 8
MAX_RECTANGLE_SIDE = 50
MAX_REQUESTED_POINTS = 12

Matrix = list[list[Fraction]]
Terms = dict[tuple[int, int], Fraction]


def _spec_header(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


def _bounded_fraction(
    value: object,
    *,
    label: str,
    maximum_part: int = MAX_EXACT_PART,
) -> Fraction:
    if isinstance(value, str) and len(value) > 64:
        raise CandidateParseError(f"{label} is too long to be a bounded rational")
    exact = fraction_value(value, label=label)
    if abs(exact.numerator) > maximum_part or exact.denominator > maximum_part:
        raise CandidateParseError(f"{label} exceeds the exact-size bound")
    return exact


def _require_int(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum}, {maximum}]")
    return value


def _matrix_text(matrix: Matrix) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _parse_matrix(value: object, *, label: str) -> Matrix:
    if not isinstance(value, list) or len(value) != 2:
        raise CandidateParseError(f"{label} must be a 2 by 2 matrix")
    matrix: Matrix = []
    for row_index, raw_row in enumerate(value):
        if not isinstance(raw_row, list) or len(raw_row) != 2:
            raise CandidateParseError(f"{label} row {row_index} must have two entries")
        matrix.append(
            [
                _bounded_fraction(
                    entry,
                    label=f"{label}[{row_index}][{column_index}]",
                )
                for column_index, entry in enumerate(raw_row)
            ]
        )
    if _matrix_determinant(matrix) == 0:
        raise CandidateParseError(f"{label} must have nonzero determinant")
    return matrix


def _matrix_determinant(matrix: Matrix) -> Fraction:
    return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]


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


def _normalize_matrix(matrix: Matrix) -> Matrix:
    denominator_lcm = 1
    for row in matrix:
        for value in row:
            denominator_lcm = math.lcm(denominator_lcm, value.denominator)
    integers = [[int(value * denominator_lcm) for value in row] for row in matrix]
    common_divisor = 0
    for row in integers:
        for value in row:
            common_divisor = math.gcd(common_divisor, abs(value))
    if common_divisor == 0:
        raise CandidateParseError("matrix must be nonzero")
    normalized = [[value // common_divisor for value in row] for row in integers]
    first_nonzero = next((value for row in normalized for value in row if value), 0)
    if first_nonzero < 0:
        normalized = [[-value for value in row] for row in normalized]
    return [[Fraction(value) for value in row] for row in normalized]


def _mobius_apply(matrix: Matrix, point: Fraction) -> Fraction:
    denominator = matrix[1][0] * point + matrix[1][1]
    if denominator == 0:
        raise CandidateParseError("requested point is a pole")
    return (matrix[0][0] * point + matrix[0][1]) / denominator


def _exact_sqrt(value: Fraction) -> Fraction | None:
    if value < 0:
        return None
    numerator_root = math.isqrt(value.numerator)
    denominator_root = math.isqrt(value.denominator)
    if (
        numerator_root * numerator_root != value.numerator
        or denominator_root * denominator_root != value.denominator
    ):
        return None
    return Fraction(numerator_root, denominator_root)


def _mobius_fixed_points(matrix: Matrix) -> list[Fraction]:
    a_value, b_value = matrix[0]
    c_value, d_value = matrix[1]
    if c_value == 0:
        raise CandidateParseError("T must have two finite rational fixed points")
    quadratic = c_value
    linear = d_value - a_value
    constant = -b_value
    discriminant = linear * linear - 4 * quadratic * constant
    if discriminant <= 0:
        raise CandidateParseError("T must have two distinct rational fixed points")
    square_root = _exact_sqrt(discriminant)
    if square_root is None:
        raise CandidateParseError("fixed points are not rational")
    first = (-linear + square_root) / (2 * quadratic)
    second = (-linear - square_root) / (2 * quadratic)
    fixed_points = sorted((first, second))
    if fixed_points[0] == fixed_points[1]:
        raise CandidateParseError("T must have two distinct fixed points")
    for fixed_point in fixed_points:
        if _mobius_apply(matrix, fixed_point) != fixed_point:
            raise CandidateParseError("fixed-point substitution failed")
    return fixed_points


def _cross_ratio(
    first: Fraction,
    second: Fraction,
    third: Fraction,
    fourth: Fraction,
) -> Fraction:
    denominator = (first - fourth) * (second - third)
    if denominator == 0:
        raise CandidateParseError("cross-ratio denominator is zero")
    return ((first - third) * (second - fourth)) / denominator


@register_verifier
class MobiusTransformVerifier(L3SpecVerifierBase):
    verifier_id = "msc30_mobius_transform_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "mobius_transform")
        transform = _parse_matrix(inputs.get("T"), label="T")
        other = _parse_matrix(inputs.get("U"), label="U")
        raw_points = inputs.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 4:
            raise CandidateParseError("points must contain z1,z2,z3,z4")
        points = [
            _bounded_fraction(point, label=f"points[{index}]")
            for index, point in enumerate(raw_points)
        ]
        if len(set(points)) != 4:
            raise CandidateParseError("the four points must be distinct")

        composition_raw = _matrix_multiply(transform, other)
        composition = _normalize_matrix(composition_raw)
        inverse_raw = _matrix_adjugate(composition_raw)
        inverse = _normalize_matrix(inverse_raw)
        product_check = _matrix_multiply(composition_raw, inverse_raw)
        if (
            product_check[0][1] != 0
            or product_check[1][0] != 0
            or product_check[0][0] != product_check[1][1]
            or product_check[0][0] == 0
        ):
            raise CandidateParseError("inverse matrix does not multiply to a scalar")

        for point in points:
            _mobius_apply(transform, point)
            _mobius_apply(other, point)
            _mobius_apply(composition, point)
        transformed_by_composition = [_mobius_apply(composition, point) for point in points]
        transformed_stepwise = [
            _mobius_apply(transform, _mobius_apply(other, point)) for point in points
        ]
        if transformed_by_composition != transformed_stepwise:
            raise CandidateParseError("matrix product does not represent T o U")
        cross_ratio_before = _cross_ratio(*points)
        cross_ratio_after = _cross_ratio(*transformed_by_composition)
        fixed_points = _mobius_fixed_points(transform)

        answer = {
            "composition_matrix": _matrix_text(composition),
            "inverse_matrix": _matrix_text(inverse),
            "fixed_points_T": [fraction_text(value) for value in fixed_points],
            "cross_ratio_before": fraction_text(cross_ratio_before),
            "cross_ratio_after": fraction_text(cross_ratio_after),
            "cross_ratio_preserved": cross_ratio_before == cross_ratio_after,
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
                cross_ratio_preserved=answer["cross_ratio_preserved"],
            ),
        )
        return answer, steps


def _sympy_rational(value: Fraction) -> sp.Rational:
    return sp.Rational(value.numerator, value.denominator)


def _fraction_from_sympy(value: sp.Expr) -> Fraction:
    exact = sp.Rational(value)
    return Fraction(int(exact.p), int(exact.q))


def _classify_planar(
    trace: Fraction,
    determinant: Fraction,
    discriminant: Fraction,
) -> str:
    if determinant < 0:
        return "saddle"
    if determinant == 0:
        raise CandidateParseError("planar determinant must be nonzero")
    if trace == 0:
        return "center"
    stable = trace < 0
    if discriminant > 0:
        return "stable_node" if stable else "unstable_node"
    if discriminant < 0:
        return "stable_spiral" if stable else "unstable_spiral"
    return "degenerate_stable_node" if stable else "degenerate_unstable_node"


@register_verifier
class PlanarOdeVerifier(L3SpecVerifierBase):
    verifier_id = "msc34_planar_ode_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "planar_ode")
        mode = inputs.get("mode")
        if mode not in ("saddle", "center", "node", "spiral"):
            raise CandidateParseError("unknown planar ODE mode")
        coefficients = {
            name: _bounded_fraction(inputs.get(name), label=name)
            for name in ("a", "b", "c", "d", "e", "f")
        }
        a_value = coefficients["a"]
        b_value = coefficients["b"]
        c_value = coefficients["c"]
        d_value = coefficients["d"]
        e_value = coefficients["e"]
        f_value = coefficients["f"]

        exact_jacobian = sp.Matrix(
            [
                [_sympy_rational(a_value), _sympy_rational(b_value)],
                [_sympy_rational(c_value), _sympy_rational(d_value)],
            ]
        )
        if exact_jacobian.det() == 0:
            raise CandidateParseError("planar Jacobian is singular")
        try:
            fixed_coordinates = exact_jacobian.LUsolve(
                sp.Matrix([-_sympy_rational(e_value), -_sympy_rational(f_value)])
            )
        except (ValueError, ZeroDivisionError) as exc:
            raise CandidateParseError("fixed-point system is not solvable") from exc
        x_value = _fraction_from_sympy(fixed_coordinates[0])
        y_value = _fraction_from_sympy(fixed_coordinates[1])
        if (
            a_value * x_value + b_value * y_value + e_value != 0
            or c_value * x_value + d_value * y_value + f_value != 0
        ):
            raise CandidateParseError("fixed point does not satisfy the affine system")

        trace = a_value + d_value
        determinant = a_value * d_value - b_value * c_value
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
            raise CandidateParseError("mode and planar classification disagree")

        fixed_point = [fraction_text(x_value), fraction_text(y_value)]
        jacobian = [[a_value, b_value], [c_value, d_value]]
        answer = {
            "fixed_point": fixed_point,
            "trace": fraction_text(trace),
            "determinant": fraction_text(determinant),
            "discriminant": fraction_text(discriminant),
            "classification": classification,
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
        return answer, steps


def _parse_polynomial_terms(value: object, *, label: str) -> Terms:
    if not isinstance(value, list) or len(value) > MAX_POLYNOMIAL_TERMS:
        raise CandidateParseError(f"{label} must be a bounded term list")
    terms: Terms = {}
    previous_powers: tuple[int, int] | None = None
    for index, raw_term in enumerate(value):
        if not isinstance(raw_term, list) or len(raw_term) != 2:
            raise CandidateParseError(f"{label}[{index}] must be [coefficient,powers]")
        coefficient = _bounded_fraction(
            raw_term[0],
            label=f"{label}[{index}] coefficient",
        )
        if coefficient == 0:
            raise CandidateParseError(f"{label} must omit zero coefficients")
        raw_powers = raw_term[1]
        if not isinstance(raw_powers, list) or len(raw_powers) != 2:
            raise CandidateParseError(f"{label}[{index}] powers must be a pair")
        x_power = _require_int(
            raw_powers[0],
            label=f"{label}[{index}] x power",
            minimum=0,
            maximum=MAX_POLYNOMIAL_DEGREE,
        )
        y_power = _require_int(
            raw_powers[1],
            label=f"{label}[{index}] y power",
            minimum=0,
            maximum=MAX_POLYNOMIAL_DEGREE,
        )
        if x_power + y_power > MAX_POLYNOMIAL_DEGREE:
            raise CandidateParseError(f"{label}[{index}] exceeds total degree 8")
        powers = (x_power, y_power)
        if previous_powers is not None and powers <= previous_powers:
            raise CandidateParseError(f"{label} must be sorted with unique powers")
        previous_powers = powers
        terms[powers] = coefficient
    return terms


def _manual_laplacian(terms: Terms) -> Terms:
    result: Terms = {}
    for (x_power, y_power), coefficient in terms.items():
        if x_power >= 2:
            powers = (x_power - 2, y_power)
            result[powers] = result.get(powers, Fraction(0)) + (
                coefficient * x_power * (x_power - 1)
            )
        if y_power >= 2:
            powers = (x_power, y_power - 2)
            result[powers] = result.get(powers, Fraction(0)) + (
                coefficient * y_power * (y_power - 1)
            )
    return {powers: coefficient for powers, coefficient in result.items() if coefficient}


def _manual_evaluate(terms: Terms, x_value: int, y_value: int) -> Fraction:
    return sum(
        (
            coefficient * x_value**x_power * y_value**y_power
            for (x_power, y_power), coefficient in terms.items()
        ),
        Fraction(0),
    )


def _terms_json(terms: Terms) -> list[list[object]]:
    return [
        [fraction_text(terms[powers]), [powers[0], powers[1]]]
        for powers in sorted(terms)
        if terms[powers] != 0
    ]


def _sympy_polynomial(terms: Terms) -> sp.Poly:
    expression = sp.Integer(0)
    for (x_power, y_power), coefficient in sorted(terms.items()):
        expression += sp.Rational(coefficient.numerator, coefficient.denominator) * (
            _X**x_power * _Y**y_power
        )
    return sp.Poly(expression, _X, _Y, domain=sp.QQ)


def _sympy_laplacian(terms: Terms) -> Terms:
    polynomial = _sympy_polynomial(terms)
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
    expression = (
        _sympy_polynomial(terms).as_expr().subs({_X: sp.Integer(x_value), _Y: sp.Integer(y_value)})
    )
    return _fraction_from_sympy(expression)


def _subtract_terms(left: Terms, right: Terms) -> Terms:
    result = dict(left)
    for powers, coefficient in right.items():
        result[powers] = result.get(powers, Fraction(0)) - coefficient
    return {powers: coefficient for powers, coefficient in result.items() if coefficient}


@register_verifier
class EllipticPdeVerifier(L3SpecVerifierBase):
    verifier_id = "msc35_elliptic_pde_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _spec_header(spec, "elliptic_pde")
        mode = inputs.get("mode")
        if mode not in ("harmonic", "poisson"):
            raise CandidateParseError("unknown elliptic PDE mode")
        u_terms = _parse_polynomial_terms(inputs.get("u_terms"), label="u_terms")
        f_terms = _parse_polynomial_terms(inputs.get("f_terms"), label="f_terms")

        laplacian = _manual_laplacian(u_terms)
        sympy_laplacian = _sympy_laplacian(u_terms)
        if laplacian != sympy_laplacian:
            raise CandidateParseError("independent Laplacian computations disagree")
        if mode == "harmonic":
            if f_terms:
                raise CandidateParseError("harmonic mode requires f = 0")
            if laplacian:
                raise CandidateParseError("harmonic mode requires Delta*u = 0")
        else:
            if f_terms != laplacian:
                raise CandidateParseError("poisson source must equal Delta*u")
        residual = _subtract_terms(laplacian, f_terms)
        if residual:
            raise CandidateParseError("polynomial residual is nonzero")

        length_x = _require_int(
            inputs.get("Lx"),
            label="Lx",
            minimum=1,
            maximum=MAX_RECTANGLE_SIDE,
        )
        length_y = _require_int(
            inputs.get("Ly"),
            label="Ly",
            minimum=1,
            maximum=MAX_RECTANGLE_SIDE,
        )
        raw_boundary_points = inputs.get("boundary_points")
        if (
            not isinstance(raw_boundary_points, list)
            or not 1 <= len(raw_boundary_points) <= MAX_REQUESTED_POINTS
        ):
            raise CandidateParseError("boundary_points must be a bounded point list")
        raw_points = inputs.get("points")
        if not isinstance(raw_points, list) or not 1 <= len(raw_points) <= MAX_REQUESTED_POINTS:
            raise CandidateParseError("points must be a bounded point list")

        boundary_points: list[tuple[int, int]] = []
        for index, raw_point in enumerate(raw_boundary_points):
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise CandidateParseError(f"boundary_points[{index}] must be a pair")
            x_value = _require_int(
                raw_point[0],
                label=f"boundary_points[{index}].x",
                minimum=0,
                maximum=length_x,
            )
            y_value = _require_int(
                raw_point[1],
                label=f"boundary_points[{index}].y",
                minimum=0,
                maximum=length_y,
            )
            if x_value not in (0, length_x) and y_value not in (0, length_y):
                raise CandidateParseError("boundary point is not on the rectangle edge")
            boundary_points.append((x_value, y_value))

        points: list[tuple[int, int]] = []
        for index, raw_point in enumerate(raw_points):
            if not isinstance(raw_point, list) or len(raw_point) != 2:
                raise CandidateParseError(f"points[{index}] must be a pair")
            x_value = _require_int(
                raw_point[0],
                label=f"points[{index}].x",
                minimum=0,
                maximum=length_x,
            )
            y_value = _require_int(
                raw_point[1],
                label=f"points[{index}].y",
                minimum=0,
                maximum=length_y,
            )
            points.append((x_value, y_value))

        boundary_values: list[str] = []
        for x_value, y_value in boundary_points:
            manual_value = _manual_evaluate(u_terms, x_value, y_value)
            if manual_value != _sympy_evaluate(u_terms, x_value, y_value):
                raise CandidateParseError("independent boundary evaluations disagree")
            boundary_values.append(fraction_text(manual_value))
        u_at_points: list[str] = []
        for x_value, y_value in points:
            manual_value = _manual_evaluate(u_terms, x_value, y_value)
            if manual_value != _sympy_evaluate(u_terms, x_value, y_value):
                raise CandidateParseError("independent point evaluations disagree")
            u_at_points.append(fraction_text(manual_value))

        answer = {
            "mode": mode,
            "laplacian_terms": _terms_json(laplacian),
            "residual_terms": _terms_json(residual),
            "boundary_values": boundary_values,
            "u_at_points": u_at_points,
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
        return answer, steps
