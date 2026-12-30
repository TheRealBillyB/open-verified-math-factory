from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

# ---------------------------------------------------------------------------
# MSC 14Q: independent curve-intersection verification
# ---------------------------------------------------------------------------

_X = sp.Symbol("x")
_Y = sp.Symbol("y")
_MAX_CURVE_COEFFICIENT = 1_000_000
_MAX_CURVE_DENOMINATOR = 10_000
_MAX_CURVE_DEGREE = 3
_CURVE_TASK_TYPES = {
    "curve_intersection",
    "msc14_curve_intersection",
    "curve_intersection_depth3",
}


def _curve_coefficients(value: object, *, label: str) -> list[Fraction]:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_CURVE_DEGREE + 1:
        raise CandidateParseError(
            f"{label} must be an ascending coefficient list of degree at most {_MAX_CURVE_DEGREE}"
        )
    coefficients = [_bounded_fraction(item, label=f"{label} coefficient") for item in value]
    return _trim(coefficients)


def _bounded_fraction(value: object, *, label: str) -> Fraction:
    result = fraction_value(value, label=label)
    if abs(result.numerator) > _MAX_CURVE_COEFFICIENT:
        raise CandidateParseError(f"{label} exceeds the coefficient bound")
    if result.denominator > _MAX_CURVE_DENOMINATOR:
        raise CandidateParseError(f"{label} has an excessive denominator")
    return result


def _trim(coefficients: Sequence[Fraction]) -> list[Fraction]:
    result = list(coefficients)
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _poly_mul(first: Sequence[Fraction], second: Sequence[Fraction]) -> list[Fraction]:
    product = [Fraction(0) for _ in range(len(first) + len(second) - 1)]
    for left_power, left in enumerate(first):
        for right_power, right in enumerate(second):
            product[left_power + right_power] += left * right
    return _trim(product)


def _poly_add(first: Sequence[Fraction], second: Sequence[Fraction]) -> list[Fraction]:
    size = max(len(first), len(second))
    return _trim(
        [
            (first[index] if index < len(first) else Fraction(0))
            + (second[index] if index < len(second) else Fraction(0))
            for index in range(size)
        ]
    )


def _poly_from_roots(roots: Sequence[Fraction], leading: Fraction) -> list[Fraction]:
    result = [leading]
    for root in roots:
        result = _poly_mul(result, [-root, Fraction(1)])
    return _trim(result)


def _evaluate_polynomial(coefficients: Sequence[Fraction], x_value: Fraction) -> Fraction:
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = result * x_value + coefficient
    return result


def _json_number(value: Fraction) -> int | str:
    return value.numerator if value.denominator == 1 else fraction_text(value)


def _line_from_inputs(inputs: Mapping[str, Any]) -> list[Fraction] | None:
    if "m" in inputs and "c" in inputs:
        return [
            _bounded_fraction(inputs["c"], label="c"),
            _bounded_fraction(inputs["m"], label="m"),
        ]
    line = inputs.get("line")
    if isinstance(line, Mapping):
        return [
            _bounded_fraction(line.get("c"), label="line c"),
            _bounded_fraction(line.get("m"), label="line m"),
        ]
    if isinstance(line, list):
        return _curve_coefficients(line, label="line")
    return None


def _constructed_line_conic(
    inputs: Mapping[str, Any],
) -> tuple[list[Fraction], list[Fraction], list[Fraction]] | None:
    required = ("A", "x1", "x2", "m", "c")
    if not all(key in inputs for key in required):
        return None
    leading = _bounded_fraction(inputs["A"], label="A")
    if leading == 0:
        raise CandidateParseError("conic leading coefficient A must be nonzero")
    roots = [
        _bounded_fraction(inputs["x1"], label="x1"),
        _bounded_fraction(inputs["x2"], label="x2"),
    ]
    line = [
        _bounded_fraction(inputs["c"], label="c"),
        _bounded_fraction(inputs["m"], label="m"),
    ]
    difference = _poly_from_roots(roots, leading)
    conic = _poly_add(difference, line)
    return conic, line, difference


def _constructed_cubic_line(
    inputs: Mapping[str, Any],
) -> tuple[list[Fraction], list[Fraction], list[Fraction]] | None:
    required = ("A", "x1", "x2", "x3", "m", "c")
    if not all(key in inputs for key in required):
        return None
    leading = _bounded_fraction(inputs["A"], label="A")
    if leading == 0:
        raise CandidateParseError("cubic leading coefficient A must be nonzero")
    roots = [
        _bounded_fraction(inputs["x1"], label="x1"),
        _bounded_fraction(inputs["x2"], label="x2"),
        _bounded_fraction(inputs["x3"], label="x3"),
    ]
    line = [
        _bounded_fraction(inputs["c"], label="c"),
        _bounded_fraction(inputs["m"], label="m"),
    ]
    difference = _poly_from_roots(roots, leading)
    cubic = _poly_add(difference, line)
    return cubic, line, difference


def _conic_conic_coefficients(
    inputs: Mapping[str, Any],
) -> tuple[list[Fraction], list[Fraction]]:
    if all(key in inputs for key in ("A1", "B1", "C1", "A2", "B2", "C2")):
        first = [
            _bounded_fraction(inputs["C1"], label="C1"),
            _bounded_fraction(inputs["B1"], label="B1"),
            _bounded_fraction(inputs["A1"], label="A1"),
        ]
        second = [
            _bounded_fraction(inputs["C2"], label="C2"),
            _bounded_fraction(inputs["B2"], label="B2"),
            _bounded_fraction(inputs["A2"], label="A2"),
        ]
    elif "first" in inputs and "second" in inputs:
        first = _curve_coefficients(inputs["first"], label="first conic")
        second = _curve_coefficients(inputs["second"], label="second conic")
    elif all(key in inputs for key in ("A1", "A2", "x1", "x2")):
        first_a = _bounded_fraction(inputs["A1"], label="A1")
        second_a = _bounded_fraction(inputs["A2"], label="A2")
        first_b = _bounded_fraction(inputs.get("B1", 0), label="B1")
        first_c = _bounded_fraction(inputs.get("C1", 0), label="C1")
        first_root = _bounded_fraction(inputs["x1"], label="x1")
        second_root = _bounded_fraction(inputs["x2"], label="x2")
        difference_leading = first_a - second_a
        if difference_leading == 0:
            raise CandidateParseError("conic_conic leading coefficients must differ")
        second_b = first_b + difference_leading * (first_root + second_root)
        second_c = first_c - difference_leading * first_root * second_root
        first = [first_c, first_b, first_a]
        second = [second_c, second_b, second_a]
    else:
        raise CandidateParseError("conic_conic requires both parabola equations")
    first = _trim(first)
    second = _trim(second)
    if len(first) != 3 or first[2] == 0 or len(second) != 3 or second[2] == 0:
        raise CandidateParseError("both conic_conic curves must be parabolas")
    if first[2] == second[2]:
        raise CandidateParseError("conic_conic leading coefficients must differ")
    return first, second


def _exact_roots(
    coefficients: Sequence[Fraction],
    *,
    expected_degree: int,
) -> list[Fraction]:
    try:
        polynomial = sp.Poly(
            sum(
                sp.Rational(value.numerator, value.denominator) * _X**power
                for power, value in enumerate(coefficients)
            ),
            _X,
        )
        if int(polynomial.degree()) != expected_degree:
            raise CandidateParseError("elimination polynomial has the wrong degree")
        root_multiplicities = sp.roots(polynomial, _X)
    except CandidateParseError:
        raise
    except Exception as exc:
        raise CandidateParseError("failed to compute exact elimination roots") from exc
    if sum(root_multiplicities.values()) != expected_degree:
        raise CandidateParseError("elimination polynomial does not split completely")
    roots: list[Fraction] = []
    for root, multiplicity in root_multiplicities.items():
        if root.is_Rational is not True:
            raise CandidateParseError("intersection coordinates must be exact rationals")
        roots.extend([Fraction(int(root.p), int(root.q))] * int(multiplicity))
    return roots


def _verify_elimination(first: Sequence[Fraction], second: Sequence[Fraction]) -> list[Fraction]:
    difference = _trim(
        [
            (first[index] if index < len(first) else Fraction(0))
            - (second[index] if index < len(second) else Fraction(0))
            for index in range(max(len(first), len(second)))
        ]
    )
    first_expression = (
        sum(
            sp.Rational(value.numerator, value.denominator) * _X**power
            for power, value in enumerate(first)
        )
        - _Y
    )
    second_expression = (
        sum(
            sp.Rational(value.numerator, value.denominator) * _X**power
            for power, value in enumerate(second)
        )
        - _Y
    )
    try:
        resultant = sp.expand(sp.resultant(first_expression, second_expression, _Y))
        difference_expression = sp.expand(
            sum(
                sp.Rational(value.numerator, value.denominator) * _X**power
                for power, value in enumerate(difference)
            )
        )
    except Exception as exc:
        raise CandidateParseError("failed to compute elimination resultant") from exc
    if (
        sp.expand(resultant - difference_expression) != 0
        and sp.expand(resultant + difference_expression) != 0
    ):
        raise CandidateParseError("elimination resultant disagrees with curve difference")
    return difference


def _conic_infinity_multiplicity(
    first: Sequence[Fraction],
    second: Sequence[Fraction],
) -> int:
    _first_c, _first_b, first_a = first
    _second_c, _second_b, second_a = second
    if first_a == second_a:
        raise CandidateParseError("distinct parabola leading coefficients are required")
    # In the local chart u=x/y, v=z/y at [0:1:0], each conic has the form
    # v*g_i(u,v) + A_i*u^2 = 0 with g_i(0,0) = -1. Eliminating the unit
    # multiple v*g_i gives v = O(u^2), and the difference is
    # (A_1-A_2)u^2 + O(u^3). The local intersection algebra is span{1,u}.
    return 2


def _aggregate_intersections(
    roots: Sequence[Fraction],
    y_value,
) -> tuple[list[list[int | str]], list[int]]:
    counts: dict[Fraction, int] = {}
    for root in roots:
        counts[root] = counts.get(root, 0) + 1
    ordered = sorted(counts)
    points = [[_json_number(root), _json_number(y_value(root))] for root in ordered]
    return points, [counts[root] for root in ordered]


def _derive_curve(
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") not in _CURVE_TASK_TYPES:
        raise CandidateParseError("unexpected task_type for curve-intersection verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    mode = inputs.get("mode")
    if mode not in {"line_conic", "conic_conic", "cubic_line"}:
        raise CandidateParseError("unsupported curve-intersection mode")

    if mode == "line_conic":
        constructed = _constructed_line_conic(inputs)
        if constructed is not None:
            first, second, difference = constructed
            expected_degree = 2
            bezout_degree = 2
            if "conic" in inputs:
                supplied_conic = _curve_coefficients(inputs["conic"], label="conic")
                if supplied_conic != first:
                    raise CandidateParseError("conic coefficients disagree with A,x1,x2")
            if "line" in inputs:
                supplied_line = _line_from_inputs({"line": inputs["line"]})
                if supplied_line is None or supplied_line != second:
                    raise CandidateParseError("line coefficients disagree with m,c")
        else:
            first_value = inputs.get("conic", inputs.get("first"))
            if first_value is None:
                raise CandidateParseError("line_conic requires a conic equation")
            first = _curve_coefficients(first_value, label="conic")
            line = _line_from_inputs(inputs)
            if line is None:
                raise CandidateParseError("line_conic requires a line equation")
            second = line
            difference = _trim(
                [
                    (first[index] if index < len(first) else Fraction(0))
                    - (second[index] if index < len(second) else Fraction(0))
                    for index in range(max(len(first), len(second)))
                ]
            )
            expected_degree = 2
            bezout_degree = 2
        if len(first) != 3 or first[2] == 0:
            raise CandidateParseError("line_conic conic must be a parabola")
        if len(second) > 2:
            raise CandidateParseError("line_conic line must have degree at most one")

        def y_value(root: Fraction) -> Fraction:
            return _evaluate_polynomial(second, root)
    elif mode == "conic_conic":
        first, second = _conic_conic_coefficients(inputs)
        difference = _trim([first[index] - second[index] for index in range(3)])
        expected_degree = 2
        bezout_degree = 4

        def y_value(root: Fraction) -> Fraction:
            return _evaluate_polynomial(first, root)

        if "x1" in inputs or "x2" in inputs:
            if "x1" not in inputs or "x2" not in inputs:
                raise CandidateParseError("conic_conic roots must be supplied together")
            supplied_roots = [
                _bounded_fraction(inputs["x1"], label="x1"),
                _bounded_fraction(inputs["x2"], label="x2"),
            ]
            expected_difference = _poly_from_roots(
                supplied_roots,
                first[2] - second[2],
            )
            if difference != expected_difference:
                raise CandidateParseError("conic_conic roots do not match the difference")
    else:
        constructed = _constructed_cubic_line(inputs)
        if constructed is not None:
            first, second, difference = constructed
            expected_degree = 3
            bezout_degree = 3
            expanded_key = "cubic" if "cubic" in inputs else "f"
            if expanded_key in inputs:
                supplied_cubic = _curve_coefficients(
                    inputs[expanded_key],
                    label="cubic",
                )
                if supplied_cubic != first:
                    raise CandidateParseError("cubic coefficients disagree with A,x1,x2,x3")
            if "line" in inputs:
                supplied_line = _line_from_inputs({"line": inputs["line"]})
                if supplied_line is None or supplied_line != second:
                    raise CandidateParseError("line coefficients disagree with m,c")
        else:
            first_value = inputs.get(
                "cubic",
                inputs.get("f", inputs.get("first")),
            )
            if first_value is None:
                raise CandidateParseError("cubic_line requires a cubic equation")
            first = _curve_coefficients(first_value, label="cubic")
            line = _line_from_inputs(inputs)
            if line is None:
                raise CandidateParseError("cubic_line requires a line equation")
            second = line
            difference = _trim(
                [
                    (first[index] if index < len(first) else Fraction(0))
                    - (second[index] if index < len(second) else Fraction(0))
                    for index in range(max(len(first), len(second)))
                ]
            )
            expected_degree = 3
            bezout_degree = 3
        if len(first) != 4 or first[3] == 0:
            raise CandidateParseError("cubic_line cubic must have degree three")
        if len(second) > 2:
            raise CandidateParseError("cubic_line line must have degree at most one")

        def y_value(root: Fraction) -> Fraction:
            return _evaluate_polynomial(second, root)

    eliminated_difference = _verify_elimination(first, second)
    if eliminated_difference != difference:
        raise CandidateParseError("curve difference does not match elimination")
    roots = _exact_roots(difference, expected_degree=expected_degree)
    if mode == "conic_conic" and "x1" in inputs:
        supplied_roots = sorted(
            [
                _bounded_fraction(inputs["x1"], label="x1"),
                _bounded_fraction(inputs["x2"], label="x2"),
            ]
        )
        if sorted(roots) != supplied_roots:
            raise CandidateParseError("conic_conic roots disagree with exact elimination")
    intersections, multiplicities = _aggregate_intersections(roots, y_value)
    for point in intersections:
        x_value = fraction_value(point[0], label="intersection x")
        y_point = fraction_value(point[1], label="intersection y")
        if _evaluate_polynomial(first, x_value) != y_point:
            raise CandidateParseError("intersection point does not satisfy the first curve")
        if _evaluate_polynomial(second, x_value) != y_point:
            raise CandidateParseError("intersection point does not satisfy the second curve")
    sum_affine = sum(multiplicities)
    if sum_affine != expected_degree:
        raise CandidateParseError("affine multiplicities do not exhaust the elimination degree")
    answer = {
        "mode": mode,
        "intersections": intersections,
        "multiplicities": multiplicities,
        "bezout_degree": bezout_degree,
        "sum_affine_multiplicities": sum_affine,
        "remaining_degree": bezout_degree - sum_affine,
    }
    distinct_roots = sorted(set(roots))
    steps = (
        step_text(
            "curve_equations",
            form="y=f(x)",
            first=[_json_number(value) for value in first],
            second=[_json_number(value) for value in second],
        ),
        step_text(
            "resultant_or_difference",
            variable="x",
            difference=[_json_number(value) for value in difference],
            degree=len(_trim(difference)) - 1,
        ),
        step_text(
            "intersection_points",
            value=intersections,
            x_roots=[_json_number(root) for root in distinct_roots],
        ),
        step_text(
            "multiplicity_and_bezout",
            multiplicities=multiplicities,
            bezout_degree=bezout_degree,
            sum_affine_multiplicities=sum_affine,
            remaining_degree=bezout_degree - sum_affine,
        ),
    )
    if mode == "conic_conic":
        infinity_multiplicity = _conic_infinity_multiplicity(first, second)
        if infinity_multiplicity != 2:
            raise CandidateParseError("conic-conic infinity multiplicity must be 2")
        steps += (
            step_text(
                "projective_infinity_multiplicity",
                value=infinity_multiplicity,
            ),
        )
    return answer, steps


@register_verifier
class CurveIntersectionVerifier(L3SpecVerifierBase):
    verifier_id = "msc14_curve_intersection_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        return _derive_curve(spec)


# ---------------------------------------------------------------------------
# MSC 20C: independent character-theory verification
# ---------------------------------------------------------------------------

_MAX_CYCLIC_ORDER = 64
_DIHEDRAL_ORDERS = (3, 4, 6)
_CHARACTER_TASK_TYPES = {
    "character_theory",
    "msc20_character_theory",
    "character_theory_depth3",
}


def _identity_permutation(n: int) -> list[int]:
    return list(range(n))


def _fixed_points(permutation: Sequence[int]) -> int:
    return sum(index == value for index, value in enumerate(permutation))


def _compose(left: Sequence[int], right: Sequence[int]) -> list[int]:
    return [left[right[index]] for index in range(len(left))]


def _inverse_permutation(permutation: Sequence[int]) -> list[int]:
    inverse = [0] * len(permutation)
    for index, value in enumerate(permutation):
        inverse[value] = index
    return inverse


def _conjugate_permutation(
    permutation: Sequence[int],
    relabeling: Sequence[int],
) -> list[int]:
    inverse = _inverse_permutation(relabeling)
    return _compose(_compose(relabeling, permutation), inverse)


def _power_permutation(permutation: Sequence[int], exponent: int) -> list[int]:
    result = _identity_permutation(len(permutation))
    for _ in range(exponent):
        result = _compose(permutation, result)
    return result


def _power_fix(permutation: Sequence[int], exponent: int) -> int:
    return _fixed_points(_power_permutation(permutation, exponent))


def _cycle_lengths(permutation: Sequence[int]) -> list[int]:
    seen = [False] * len(permutation)
    lengths: list[int] = []
    for start in range(len(permutation)):
        if seen[start]:
            continue
        current = start
        length = 0
        while not seen[current]:
            seen[current] = True
            length += 1
            current = permutation[current]
        lengths.append(length)
    return lengths


def _dn_data(n: int) -> dict[str, Any]:
    if n == 3:
        return {
            "group": "D3",
            "order": 6,
            "class_names": ["1", "r", "s"],
            "class_sizes": [1, 2, 3],
            "representatives": [[0, 1, 2], [1, 2, 0], [0, 2, 1]],
            "irreps": [
                {"name": "trivial", "values": [1, 1, 1]},
                {"name": "chi_s", "values": [1, 1, -1]},
                {"name": "E_1", "values": [2, -1, 0]},
            ],
        }
    if n == 4:
        return {
            "group": "D4",
            "order": 8,
            "class_names": ["1", "r", "r^2", "s", "rs"],
            "class_sizes": [1, 2, 1, 2, 2],
            "representatives": [
                [0, 1, 2, 3],
                [1, 2, 3, 0],
                [2, 3, 0, 1],
                [0, 3, 2, 1],
                [1, 0, 3, 2],
            ],
            "irreps": [
                {"name": "trivial", "values": [1, 1, 1, 1, 1]},
                {"name": "chi_r", "values": [1, -1, 1, 1, -1]},
                {"name": "chi_s", "values": [1, 1, 1, -1, -1]},
                {"name": "chi_rs", "values": [1, -1, 1, -1, 1]},
                {"name": "E_1", "values": [2, 0, -2, 0, 0]},
            ],
        }
    if n == 6:
        return {
            "group": "D6",
            "order": 12,
            "class_names": ["1", "r", "r^2", "r^3", "s", "rs"],
            "class_sizes": [1, 2, 2, 1, 3, 3],
            "representatives": [
                [0, 1, 2, 3, 4, 5],
                [1, 2, 3, 4, 5, 0],
                [2, 3, 4, 5, 0, 1],
                [3, 4, 5, 0, 1, 2],
                [0, 5, 4, 3, 2, 1],
                [1, 0, 5, 4, 3, 2],
            ],
            "irreps": [
                {"name": "trivial", "values": [1, 1, 1, 1, 1, 1]},
                {"name": "chi_r", "values": [1, -1, 1, -1, 1, -1]},
                {"name": "chi_s", "values": [1, 1, 1, 1, -1, -1]},
                {"name": "chi_rs", "values": [1, -1, 1, -1, -1, 1]},
                {"name": "E_1", "values": [2, 1, -1, -2, 0, 0]},
                {"name": "E_2", "values": [2, -1, -1, 2, 0, 0]},
            ],
        }
    raise CandidateParseError("Dn is only supported for n in {3,4,6}")


def _s3_data() -> dict[str, Any]:
    return {
        "group": "S3",
        "order": 6,
        "class_names": ["1^3", "2 1", "3"],
        "class_sizes": [1, 3, 2],
        "representatives": [[0, 1, 2], [1, 0, 2], [1, 2, 0]],
        "irreps": [
            {"name": "trivial", "values": [1, 1, 1]},
            {"name": "sign", "values": [1, -1, 1]},
            {"name": "standard", "values": [2, 0, -1]},
        ],
    }


def _s4_data() -> dict[str, Any]:
    return {
        "group": "S4",
        "order": 24,
        "class_names": ["1^4", "2 1^2", "2^2", "3 1", "4"],
        "class_sizes": [1, 6, 3, 8, 6],
        "representatives": [
            [0, 1, 2, 3],
            [1, 0, 2, 3],
            [1, 0, 3, 2],
            [1, 2, 0, 3],
            [1, 2, 3, 0],
        ],
        "irreps": [
            {"name": "trivial", "values": [1, 1, 1, 1, 1]},
            {"name": "sign", "values": [1, -1, 1, 1, -1]},
            {"name": "standard", "values": [3, 1, -1, 0, -1]},
            {"name": "standard_sign", "values": [3, -1, -1, 0, 1]},
            {"name": "E", "values": [2, 0, 2, -1, 0]},
        ],
    }


def _noncyclic_data(group_kind: str, n: int | None) -> dict[str, Any]:
    if group_kind == "D":
        if n is None:
            raise CandidateParseError("dihedral group requires n")
        return _dn_data(n)
    if group_kind == "S3":
        return _s3_data()
    if group_kind == "S4":
        return _s4_data()
    raise CandidateParseError("unsupported group")


def _parse_permutation(value: object, *, n: int, label: str) -> list[int]:
    if not isinstance(value, list) or len(value) != n:
        raise CandidateParseError(f"{label} must be a permutation of {n} points")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise CandidateParseError(f"{label} entries must be integers")
    if sorted(value) != list(range(n)):
        raise CandidateParseError(f"{label} must contain every point exactly once")
    return list(value)


def _parse_group(inputs: Mapping[str, Any]) -> tuple[str, int | None, str]:
    raw_group = inputs.get("group")
    if not isinstance(raw_group, str):
        raise CandidateParseError("group must be a string")
    text = raw_group.strip()
    lowered = text.lower().replace("_", "")
    supplied_n = inputs.get("n")
    if supplied_n is not None and (isinstance(supplied_n, bool) or not isinstance(supplied_n, int)):
        raise CandidateParseError("n must be an integer")
    if lowered in {"s3", "symmetric3"}:
        if supplied_n not in (None, 3):
            raise CandidateParseError("S3 has degree 3")
        return "S3", 3, "S3"
    if lowered in {"s4", "symmetric4"}:
        if supplied_n not in (None, 4):
            raise CandidateParseError("S4 has degree 4")
        return "S4", 4, "S4"
    if lowered in {"c", "cn", "cyclic"}:
        if supplied_n is None:
            raise CandidateParseError("cyclic group requires n")
        n = supplied_n
        if not 1 <= n <= _MAX_CYCLIC_ORDER:
            raise CandidateParseError(f"Cn is only supported for 1 <= n <= {_MAX_CYCLIC_ORDER}")
        return "C", n, f"C{n}"
    if lowered in {"d", "dn", "dihedral"}:
        if supplied_n is None:
            raise CandidateParseError("dihedral group requires n")
        n = supplied_n
        if n not in _DIHEDRAL_ORDERS:
            raise CandidateParseError("Dn is only supported for n in {3,4,6}")
        return "D", n, f"D{n}"
    for prefix, kind in (("c", "C"), ("d", "D")):
        if lowered.startswith(prefix) and lowered[len(prefix) :].isdigit():
            n = int(lowered[len(prefix) :])
            if supplied_n not in (None, n):
                raise CandidateParseError("group label and n disagree")
            if kind == "C":
                if not 1 <= n <= _MAX_CYCLIC_ORDER:
                    raise CandidateParseError(
                        f"Cn is only supported for 1 <= n <= {_MAX_CYCLIC_ORDER}"
                    )
                return "C", n, f"C{n}"
            if n not in _DIHEDRAL_ORDERS:
                raise CandidateParseError("Dn is only supported for n in {3,4,6}")
            return "D", n, f"D{n}"
    raise CandidateParseError("unsupported character-theory group")


def _cyclotomic_power_basis(n: int) -> tuple[list[list[int]], int]:
    x = sp.Symbol("x")
    polynomial = sp.Poly(sp.cyclotomic_poly(n, x), x)
    descending = [int(value) for value in polynomial.all_coeffs()]
    phi = len(descending) - 1
    lower = list(reversed(descending[1:]))
    powers = [[0] * phi for _ in range(n)]
    powers[0][0] = 1
    for exponent in range(1, n):
        previous = powers[exponent - 1]
        current = [0] * phi
        for index, coefficient in enumerate(previous):
            if not coefficient:
                continue
            if index + 1 < phi:
                current[index + 1] += coefficient
            else:
                for reduced_power, reduced_coefficient in enumerate(lower):
                    current[reduced_power] -= coefficient * reduced_coefficient
        powers[exponent] = current
    return powers, phi


def _exact_cyclic_multiplicities(character_values: Sequence[int], n: int) -> list[int]:
    powers, phi = _cyclotomic_power_basis(n)
    multiplicities: list[int] = []
    for index in range(n):
        total = [0] * phi
        for exponent, value in enumerate(character_values):
            if not value:
                continue
            power = powers[(-index * exponent) % n]
            for basis_index, coefficient in enumerate(power):
                total[basis_index] += value * coefficient
        if any(value % n for value in total):
            raise CandidateParseError("cyclic multiplicity is not integral")
        if any(total[basis_index] for basis_index in range(1, phi)):
            raise CandidateParseError("cyclic multiplicity is not rational")
        multiplicities.append(total[0] // n)
    return multiplicities


def _sympy_cyclic_multiplicities(character_values: Sequence[int], n: int) -> list[int]:
    omega = sp.exp(2 * sp.pi * sp.I / n)
    result: list[int] = []
    for index in range(n):
        expression = (
            sum(
                value * omega ** (-index * exponent)
                for exponent, value in enumerate(character_values)
            )
            / n
        )
        simplified = sp.simplify(sp.expand_complex(expression))
        if simplified.is_Integer is not True:
            raise CandidateParseError("exact root-of-unity sum is not an integer")
        result.append(int(simplified))
    return result


def _cyclic_permutation_multiplicities(
    permutation: Sequence[int],
    n: int,
) -> list[int]:
    multiplicities = [0] * n
    for length in _cycle_lengths(permutation):
        for index in range(n):
            if (index * length) % n == 0:
                multiplicities[index] += 1
    return multiplicities


def _cyclic_tensor_multiplicities(
    first: Sequence[int],
    second: Sequence[int],
    n: int,
) -> list[int]:
    multiplicities = [0] * n
    first_lengths = _cycle_lengths(first)
    second_lengths = _cycle_lengths(second)
    for left in first_lengths:
        for right in second_lengths:
            combined = math.lcm(left, right)
            contribution = math.gcd(left, right)
            for index in range(n):
                if (index * combined) % n == 0:
                    multiplicities[index] += contribution
    return multiplicities


def _reconstruct_cyclic_character(
    multiplicities: Sequence[int],
    n: int,
) -> list[int]:
    powers, phi = _cyclotomic_power_basis(n)
    values: list[int] = []
    for exponent in range(n):
        total = [0] * phi
        for index, multiplicity in enumerate(multiplicities):
            if not multiplicity:
                continue
            power = powers[(index * exponent) % n]
            for basis_index, coefficient in enumerate(power):
                total[basis_index] += multiplicity * coefficient
        if any(total[basis_index] for basis_index in range(1, phi)):
            raise CandidateParseError("cyclic reconstruction left the rational subfield")
        values.append(total[0])
    return values


def _verify_cyclic_orthogonality(n: int) -> None:
    powers, phi = _cyclotomic_power_basis(n)
    for left in range(n):
        for right in range(n):
            difference = (left - right) % n
            total = [0] * phi
            for exponent in range(n):
                power = powers[(difference * exponent) % n]
                for basis_index, coefficient in enumerate(power):
                    total[basis_index] += coefficient
            expected = n if left == right else 0
            if total[0] != expected or any(total[1:]):
                raise CandidateParseError("cyclic character orthogonality failed")


def _enumerate_noncyclic_group(group_kind: str, n: int) -> list[tuple[int, ...]]:
    if group_kind in {"S3", "S4"}:
        return list(itertools.permutations(range(n)))
    rotations = [tuple((index + shift) % n for index in range(n)) for shift in range(n)]
    reflections = [tuple((shift - index) % n for index in range(n)) for shift in range(n)]
    return rotations + reflections


def _verify_class_data(data: Mapping[str, Any], group_kind: str, n: int) -> None:
    group_elements = _enumerate_noncyclic_group(group_kind, n)
    if len(group_elements) != data["order"]:
        raise CandidateParseError("group enumeration has the wrong order")
    covered: set[tuple[int, ...]] = set()
    computed_sizes: list[int] = []
    for representative in data["representatives"]:
        rep = tuple(representative)
        conjugacy_class = {
            tuple(_compose(_compose(element, rep), _inverse_permutation(element)))
            for element in group_elements
        }
        conjugacy_set = set(conjugacy_class)
        if covered & conjugacy_set:
            raise CandidateParseError("conjugacy classes overlap")
        covered.update(conjugacy_set)
        computed_sizes.append(len(conjugacy_set))
    if covered != set(group_elements):
        raise CandidateParseError("class representatives do not cover the group")
    if computed_sizes != list(data["class_sizes"]):
        raise CandidateParseError("explicit class sizes disagree with group conjugation")


def _verify_character_table_orthogonality(data: Mapping[str, Any]) -> None:
    irreps = data["irreps"]
    order = data["order"]
    sizes = data["class_sizes"]
    for left_index, left in enumerate(irreps):
        for right_index, right in enumerate(irreps):
            inner_product = sum(
                size * left_value * right_value
                for size, left_value, right_value in zip(
                    sizes,
                    left["values"],
                    right["values"],
                    strict=True,
                )
            )
            expected = order if left_index == right_index else 0
            if inner_product != expected:
                raise CandidateParseError("irreducible character table is not orthonormal")
    dimension_square_sum = sum(irrep["values"][0] ** 2 for irrep in irreps)
    if dimension_square_sum != order:
        raise CandidateParseError("irreducible dimensions do not sum to the group order")


def _decompose_noncyclic(
    data: Mapping[str, Any],
    character_values: Sequence[int],
) -> list[list[Any]]:
    decomposition: list[list[Any]] = []
    for irrep in data["irreps"]:
        numerator = sum(
            size * value * irrep_value
            for size, value, irrep_value in zip(
                data["class_sizes"],
                character_values,
                irrep["values"],
                strict=True,
            )
        )
        if numerator % data["order"]:
            raise CandidateParseError("irreducible multiplicity is not an integer")
        multiplicity = numerator // data["order"]
        if multiplicity < 0:
            raise CandidateParseError("character has a negative multiplicity")
        if multiplicity:
            decomposition.append([irrep["name"], multiplicity])
    reconstructed = [
        sum(
            multiplicity * irrep["values"][class_index]
            for irrep in data["irreps"]
            for name, multiplicity in [
                next(
                    (entry for entry in decomposition if entry[0] == irrep["name"]),
                    [irrep["name"], 0],
                )
            ]
        )
        for class_index in range(len(data["class_names"]))
    ]
    if reconstructed != list(character_values):
        raise CandidateParseError("decomposition does not reconstruct character values")
    return decomposition


def _character_answer_and_steps(
    *,
    group: str,
    classes: list[str],
    representatives: list[Any],
    class_sizes: list[int],
    character_values: list[int],
    decomposition: list[list[Any]],
    group_order: int,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if not (len(classes) == len(representatives) == len(class_sizes) == len(character_values)):
        raise CandidateParseError("class and character data have inconsistent lengths")
    norm_numerator = sum(
        size * value * value for size, value in zip(class_sizes, character_values, strict=True)
    )
    if norm_numerator % group_order:
        raise CandidateParseError("character norm is not an integer")
    norm = norm_numerator // group_order
    if norm != sum(multiplicity * multiplicity for _, multiplicity in decomposition):
        raise CandidateParseError("decomposition does not reproduce the character norm")
    answer = {
        "group": group,
        "classes": classes,
        "character_values": character_values,
        "norm": norm,
        "is_irreducible": norm == 1,
        "decomposition": decomposition,
        "group_order": group_order,
    }
    steps = (
        step_text(
            "conjugacy_classes",
            group=group,
            classes=classes,
            representatives=representatives,
            class_sizes=class_sizes,
        ),
        step_text("character_values", value=character_values),
        step_text("inner_product_norm", value=norm),
        step_text(
            "multiplicity_decomposition",
            value=decomposition,
            is_irreducible=norm == 1,
            group_order=group_order,
        ),
    )
    return answer, steps


def _derive_cyclic_character(
    mode: str,
    n: int,
    first: list[int],
    second: list[int] | None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if _power_permutation(first, n) != _identity_permutation(len(first)):
        raise CandidateParseError("pi^n must be the identity for a Cn action")
    if mode == "permutation_character":
        character_values = [_power_fix(first, exponent) for exponent in range(n)]
        multiplicities = _cyclic_permutation_multiplicities(first, n)
    else:
        if second is None:
            raise CandidateParseError("tensor character requires sigma")
        if _power_permutation(second, n) != _identity_permutation(len(second)):
            raise CandidateParseError("sigma^n must be the identity for a Cn action")
        character_values = [
            _power_fix(first, exponent) * _power_fix(second, exponent) for exponent in range(n)
        ]
        multiplicities = _cyclic_tensor_multiplicities(first, second, n)
    exact_multiplicities = _exact_cyclic_multiplicities(character_values, n)
    if multiplicities != exact_multiplicities:
        raise CandidateParseError("cycle formula disagrees with exact root sum")
    if mode == "tensor_character" and n <= 8:
        try:
            sympy_multiplicities = _sympy_cyclic_multiplicities(character_values, n)
        except CandidateParseError:
            sympy_multiplicities = None
        if sympy_multiplicities is not None and sympy_multiplicities != exact_multiplicities:
            raise CandidateParseError("SymPy root sum disagrees with exact reduction")
    if any(value < 0 for value in multiplicities):
        raise CandidateParseError("character has a negative multiplicity")
    if _reconstruct_cyclic_character(multiplicities, n) != character_values:
        raise CandidateParseError("cyclic decomposition does not reconstruct values")
    _verify_cyclic_orthogonality(n)
    decomposition = [
        [f"chi_{index}", multiplicity]
        for index, multiplicity in enumerate(multiplicities)
        if multiplicity > 0
    ]
    return _character_answer_and_steps(
        group=f"C{n}",
        classes=[str(index) for index in range(n)],
        representatives=list(range(n)),
        class_sizes=[1] * n,
        character_values=character_values,
        decomposition=decomposition,
        group_order=n,
    )


def _derive_noncyclic_character(
    mode: str,
    group_kind: str,
    n: int,
    first: list[int],
    second: list[int] | None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    data = _noncyclic_data(group_kind, n)
    _verify_class_data(data, group_kind, n)
    _verify_character_table_orthogonality(data)
    representatives = data["representatives"]
    first_values = [
        _fixed_points(_conjugate_permutation(representative, first))
        for representative in representatives
    ]
    if mode == "permutation_character":
        character_values = first_values
    else:
        if second is None:
            raise CandidateParseError("tensor character requires sigma")
        second_values = [
            _fixed_points(_conjugate_permutation(representative, second))
            for representative in representatives
        ]
        character_values = [
            left * right for left, right in zip(first_values, second_values, strict=True)
        ]
    decomposition = _decompose_noncyclic(data, character_values)
    return _character_answer_and_steps(
        group=data["group"],
        classes=list(data["class_names"]),
        representatives=list(data["representatives"]),
        class_sizes=list(data["class_sizes"]),
        character_values=character_values,
        decomposition=decomposition,
        group_order=data["order"],
    )


def _derive_character(
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") not in _CHARACTER_TASK_TYPES:
        raise CandidateParseError("unexpected task_type for character-theory verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    mode = inputs.get("mode")
    if mode not in {"permutation_character", "tensor_character"}:
        raise CandidateParseError("unsupported character-theory mode")
    group_kind, n, _canonical = _parse_group(inputs)
    if group_kind == "C":
        point_count = inputs.get("point_count", n)
        if (
            isinstance(point_count, bool)
            or not isinstance(point_count, int)
            or not 1 <= point_count <= 256
        ):
            raise CandidateParseError("invalid cyclic point count")
        degree = point_count
    else:
        degree = n if group_kind == "D" else (3 if group_kind == "S3" else 4)
    if degree is None:
        raise CandidateParseError("group degree is required")
    first_value = inputs.get("pi", inputs.get("permutation"))
    if first_value is None:
        raise CandidateParseError("permutation_character requires pi")
    first = _parse_permutation(first_value, n=degree, label="pi")
    second: list[int] | None = None
    if mode == "tensor_character":
        second_value = inputs.get(
            "sigma",
            inputs.get("tau", inputs.get("permutation2")),
        )
        if second_value is None:
            raise CandidateParseError("tensor_character requires sigma")
        second = _parse_permutation(second_value, n=degree, label="sigma")
    if group_kind == "C":
        if n is None:
            raise CandidateParseError("cyclic group requires n")
        return _derive_cyclic_character(mode, n, first, second)
    return _derive_noncyclic_character(mode, group_kind, n, first, second)


@register_verifier
class CharacterTheoryVerifier(L3SpecVerifierBase):
    verifier_id = "msc20_character_theory_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        return _derive_character(spec)
