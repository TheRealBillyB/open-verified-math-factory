from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

# ---------------------------------------------------------------------------
# MSC 14Q: intersections of plane curves
# ---------------------------------------------------------------------------

_CURVE_MODES = ("line_conic", "conic_conic", "cubic_line")
_CURVE_ANSWER_FIELDS = [
    "mode",
    "intersections",
    "multiplicities",
    "bezout_degree",
    "sum_affine_multiplicities",
    "remaining_degree",
]
_CURVE_OUTPUT_CONVENTION = (
    "Return a JSON object with exactly the keys mode, intersections, "
    "multiplicities, bezout_degree, sum_affine_multiplicities, and "
    "remaining_degree. mode must be the stated mode string. intersections is "
    "the list of affine intersection points [x,y], sorted lexicographically by "
    "(x,y) with duplicate points merged; multiplicities is the aligned list of "
    "positive integer intersection multiplicities. Coordinates are exact "
    "integers in these instances. bezout_degree is the product of the curve "
    "degrees, sum_affine_multiplicities is the sum of the listed "
    "multiplicities, and remaining_degree equals bezout_degree minus that sum."
)


def _trim(coefficients: list[Fraction]) -> list[Fraction]:
    result = list(coefficients)
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _poly_mul(first: list[Fraction], second: list[Fraction]) -> list[Fraction]:
    product = [Fraction(0) for _ in range(len(first) + len(second) - 1)]
    for left_power, left in enumerate(first):
        for right_power, right in enumerate(second):
            product[left_power + right_power] += left * right
    return _trim(product)


def _poly_add(first: list[Fraction], second: list[Fraction]) -> list[Fraction]:
    size = max(len(first), len(second))
    return _trim(
        [
            (first[index] if index < len(first) else Fraction(0))
            + (second[index] if index < len(second) else Fraction(0))
            for index in range(size)
        ]
    )


def _poly_scale(coefficients: list[Fraction], scalar: Fraction) -> list[Fraction]:
    return _trim([scalar * value for value in coefficients])


def _poly_from_roots(roots: list[Fraction], leading: Fraction) -> list[Fraction]:
    result = [leading]
    for root in roots:
        result = _poly_mul(result, [-root, Fraction(1)])
    return _trim(result)


def _evaluate_polynomial(coefficients: list[Fraction], x_value: Fraction) -> Fraction:
    result = Fraction(0)
    for coefficient in reversed(coefficients):
        result = result * x_value + coefficient
    return result


def _json_number(value: Fraction) -> int | str:
    return value.numerator if value.denominator == 1 else fraction_text(value)


def _polynomial_text(coefficients: list[Fraction]) -> str:
    pieces: list[str] = []
    for power in range(len(coefficients) - 1, -1, -1):
        coefficient = coefficients[power]
        if not coefficient:
            continue
        magnitude = abs(coefficient)
        if power == 0:
            body = fraction_text(magnitude)
        else:
            variable = "x" if power == 1 else f"x**{power}"
            body = variable if magnitude == 1 else f"{fraction_text(magnitude)}*{variable}"
        if not pieces:
            pieces.append(body if coefficient > 0 else f"-{body}")
        else:
            pieces.append(f" {'+' if coefficient > 0 else '-'} {body}")
    return "".join(pieces) if pieces else "0"


def _aggregate_intersections(
    roots: list[Fraction],
    y_value,
) -> tuple[list[list[int | str]], list[int]]:
    counts: dict[Fraction, int] = {}
    for root in roots:
        counts[root] = counts.get(root, 0) + 1
    ordered = sorted(counts)
    points = [[_json_number(root), _json_number(y_value(root))] for root in ordered]
    multiplicities = [counts[root] for root in ordered]
    return points, multiplicities


def _conic_infinity_multiplicity(
    first: list[Fraction],
    second: list[Fraction],
) -> int:
    _first_c, _first_b, first_a = first
    _second_c, _second_b, second_a = second
    if first_a == second_a:
        raise ArithmeticError("distinct parabola leading coefficients are required")
    # In the local chart u=x/y, v=z/y at [0:1:0], each conic has the form
    # v*g_i(u,v) + A_i*u^2 = 0 with g_i(0,0) = -1. Eliminating the unit
    # multiple v*g_i gives v = O(u^2), and the difference is
    # (A_1-A_2)u^2 + O(u^3). The local intersection algebra is span{1,u}.
    return 2


def _curve_steps(
    *,
    first: list[Fraction],
    second: list[Fraction],
    difference: list[Fraction],
    roots: list[Fraction],
    intersections: list[list[int | str]],
    multiplicities: list[int],
    bezout_degree: int,
    projective_infinity_multiplicity: int = 0,
) -> tuple[str, ...]:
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
            sum_affine_multiplicities=sum(multiplicities),
            remaining_degree=bezout_degree - sum(multiplicities),
        ),
    )
    if projective_infinity_multiplicity:
        steps += (
            step_text(
                "projective_infinity_multiplicity",
                value=projective_infinity_multiplicity,
            ),
        )
    return steps


def _curve_answer(
    mode: str,
    intersections: list[list[int | str]],
    multiplicities: list[int],
    bezout_degree: int,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "intersections": intersections,
        "multiplicities": multiplicities,
        "bezout_degree": bezout_degree,
        "sum_affine_multiplicities": sum(multiplicities),
        "remaining_degree": bezout_degree - sum(multiplicities),
    }


def _line_conic_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    bound = 4 + 2 * difficulty
    root_bound = 2 + difficulty
    leading = 0
    while leading == 0:
        leading = rng.randint(-bound, bound)
    first_root = rng.randint(-root_bound, root_bound)
    second_root = first_root if rng.random() < 0.28 else rng.randint(-root_bound, root_bound)
    slope = rng.randint(-bound, bound)
    intercept = rng.randint(-bound, bound)
    roots = [Fraction(first_root), Fraction(second_root)]
    line = [Fraction(intercept), Fraction(slope)]
    difference = _poly_from_roots(roots, Fraction(leading))
    conic = _poly_add(difference, line)
    intersections, multiplicities = _aggregate_intersections(
        roots,
        lambda root: slope * root + intercept,
    )
    answer = _curve_answer("line_conic", intersections, multiplicities, 2)
    steps = _curve_steps(
        first=conic,
        second=line,
        difference=difference,
        roots=roots,
        intersections=intersections,
        multiplicities=multiplicities,
        bezout_degree=2,
    )
    inputs = {
        "mode": "line_conic",
        "A": leading,
        "x1": first_root,
        "x2": second_root,
        "m": slope,
        "c": intercept,
    }
    spec = {
        "spec_version": 1,
        "task_type": "curve_intersection",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_CURVE_ANSWER_FIELDS)},
    }
    return (
        spec,
        json_answer(answer),
        steps,
        "curve_intersection:mode=line_conic"
        f":A={leading}:roots={tuple(sorted((first_root, second_root)))}"
        f":m={slope}:c={intercept}",
    )


def _conic_conic_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    bound = 4 + 2 * difficulty
    root_bound = 2 + difficulty
    while True:
        first_a = rng.randint(-bound, bound)
        second_a = rng.randint(-bound, bound)
        if first_a != 0 and second_a != 0 and first_a != second_a:
            break
    difference_leading = first_a - second_a
    first_root = rng.randint(-root_bound, root_bound)
    second_root = first_root if rng.random() < 0.28 else rng.randint(-root_bound, root_bound)
    first_b = rng.randint(-bound, bound)
    first_c = rng.randint(-bound, bound)
    second_b = first_b + difference_leading * (first_root + second_root)
    second_c = first_c - difference_leading * first_root * second_root
    first = [Fraction(first_c), Fraction(first_b), Fraction(first_a)]
    second = [Fraction(second_c), Fraction(second_b), Fraction(second_a)]
    difference = _trim(
        [first[index] - second[index] for index in range(max(len(first), len(second)))]
    )
    roots = [Fraction(first_root), Fraction(second_root)]
    intersections, multiplicities = _aggregate_intersections(
        roots,
        lambda root: _evaluate_polynomial(first, root),
    )
    answer = _curve_answer("conic_conic", intersections, multiplicities, 4)
    steps = _curve_steps(
        first=first,
        second=second,
        difference=difference,
        roots=roots,
        intersections=intersections,
        multiplicities=multiplicities,
        bezout_degree=4,
        projective_infinity_multiplicity=_conic_infinity_multiplicity(
            first,
            second,
        ),
    )
    inputs = {
        "mode": "conic_conic",
        "A1": first_a,
        "B1": first_b,
        "C1": first_c,
        "A2": second_a,
        "B2": second_b,
        "C2": second_c,
    }
    spec = {
        "spec_version": 1,
        "task_type": "curve_intersection",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_CURVE_ANSWER_FIELDS)},
    }
    return spec, json_answer(answer), steps, f"curve_intersection:{json_answer(inputs)}"


def _cubic_line_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    bound = 4 + 2 * difficulty
    root_bound = 2 + difficulty
    leading = 0
    while leading == 0:
        leading = rng.randint(-bound, bound)
    first_root = rng.randint(-root_bound, root_bound)
    second_root = first_root if rng.random() < 0.24 else rng.randint(-root_bound, root_bound)
    third_root = first_root if rng.random() < 0.18 else rng.randint(-root_bound, root_bound)
    if rng.random() < 0.16:
        third_root = second_root
    slope = rng.randint(-bound, bound)
    intercept = rng.randint(-bound, bound)
    roots = [Fraction(first_root), Fraction(second_root), Fraction(third_root)]
    line = [Fraction(intercept), Fraction(slope)]
    difference = _poly_from_roots(roots, Fraction(leading))
    cubic = _poly_add(difference, line)
    intersections, multiplicities = _aggregate_intersections(
        roots,
        lambda root: slope * root + intercept,
    )
    answer = _curve_answer("cubic_line", intersections, multiplicities, 3)
    steps = _curve_steps(
        first=cubic,
        second=line,
        difference=difference,
        roots=roots,
        intersections=intersections,
        multiplicities=multiplicities,
        bezout_degree=3,
    )
    inputs = {
        "mode": "cubic_line",
        "A": leading,
        "x1": first_root,
        "x2": second_root,
        "x3": third_root,
        "m": slope,
        "c": intercept,
    }
    spec = {
        "spec_version": 1,
        "task_type": "curve_intersection",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_CURVE_ANSWER_FIELDS)},
    }
    return (
        spec,
        json_answer(answer),
        steps,
        "curve_intersection:mode=cubic_line"
        f":A={leading}:roots={tuple(sorted((first_root, second_root, third_root)))}"
        f":m={slope}:c={intercept}",
    )


def _build_curve_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    mode = _CURVE_MODES[0 if difficulty <= 3 else 1 if difficulty <= 7 else 2]
    if mode == "line_conic":
        return _line_conic_spec(rng, difficulty)
    if mode == "conic_conic":
        return _conic_conic_spec(rng, difficulty)
    return _cubic_line_spec(rng, difficulty)


def _curve_prompt(spec: dict[str, Any], *, word: bool) -> str:
    values = spec["inputs"]
    mode = values["mode"]
    if mode == "line_conic":
        detail = (
            f"the parabola y = A(x-x1)(x-x2) + m*x + c and the line "
            f"y = m*x + c with A = {values['A']}, x1 = {values['x1']}, "
            f"x2 = {values['x2']}, m = {values['m']}, and c = {values['c']}"
        )
        degree_note = (
            "The parabola and line both have degree at most 2 and 1, so the Bezout degree is 2."
        )
    elif mode == "conic_conic":
        first_polynomial = _polynomial_text(
            [
                Fraction(values["C1"]),
                Fraction(values["B1"]),
                Fraction(values["A1"]),
            ]
        )
        second_polynomial = _polynomial_text(
            [
                Fraction(values["C2"]),
                Fraction(values["B2"]),
                Fraction(values["A2"]),
            ]
        )
        detail = f"the two parabolas y = {first_polynomial} and y = {second_polynomial}"
        degree_note = (
            "Each conic has degree 2, so the Bezout degree is 4. Here the two "
            "parabolas have exactly two affine intersection points counted with "
            "multiplicity, and the remaining 2 units of intersection "
            "multiplicity lie at their common point [0:1:0] at infinity. Thus "
            "remaining_degree is 4 minus the affine multiplicity sum, namely 2."
        )
    else:
        detail = (
            f"the cubic y = {values['A']}*(x-x1)(x-x2)(x-x3) + m*x + c and the "
            f"line y = m*x + c with A = {values['A']}, x1 = {values['x1']}, "
            f"x2 = {values['x2']}, x3 = {values['x3']}, m = {values['m']}, and "
            f"c = {values['c']}"
        )
        degree_note = "The cubic and line have degrees 3 and 1, so the Bezout degree is 3."
    if word:
        opening = (
            "A drafting program must locate every crossing of two plotted "
            f"curves. The curves are {detail}. "
        )
    else:
        opening = f"Consider {detail}. "
    return (
        f"{opening}Find all affine intersection points, combine repeated roots "
        "into one point with the corresponding multiplicity, and sort the "
        f"points lexicographically by (x,y). {degree_note} "
        f"Use mode={mode!r}. {_CURVE_OUTPUT_CONVENTION}"
    )


@register_generator
class CurveIntersectionGenerator(L3SpecGenerator):
    generator_id = "msc14_curve_intersection_v1"
    verifier_id = "msc14_curve_intersection_verifier_v1"
    msc_codes = ("14Q05",)
    msc_primary = "14"
    branch_name = "algebraic_geometry_curve_intersection"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc14_curve_intersection_family"
    seed_scope = "msc14_curve_intersection_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _build_curve_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _curve_prompt(spec, word=False)


@register_generator
class CurveIntersectionWordProblemGenerator(CurveIntersectionGenerator):
    generator_id = "msc14_curve_intersection_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _curve_prompt(spec, word=True)


# ---------------------------------------------------------------------------
# MSC 20C: character theory
# ---------------------------------------------------------------------------

_CHARACTER_MODES = ("permutation_character", "tensor_character")
_CHARACTER_ANSWER_FIELDS = [
    "group",
    "classes",
    "character_values",
    "norm",
    "is_irreducible",
    "decomposition",
    "group_order",
]
_CHARACTER_OUTPUT_CONVENTION = (
    "Return a JSON object with exactly the keys group, classes, "
    "character_values, norm, is_irreducible, decomposition, and group_order. "
    "group is the canonical group label, classes is the ordered list of "
    "conjugacy-class names, and character_values is the aligned list of "
    "integer character values on those classes. norm is the squared character "
    "norm <chi,chi> = (1/|G|)*sum_g chi(g)^2, an integer equal to the sum of "
    "the squared irreducible multiplicities. is_irreducible is true exactly "
    "when norm = 1. decomposition is the list [irrep_name,multiplicity] for "
    "positive multiplicities only, in the stated irreducible order, and "
    "group_order is |G|."
)


def _identity_permutation(n: int) -> list[int]:
    return list(range(n))


def _fixed_points(permutation: list[int]) -> int:
    return sum(index == value for index, value in enumerate(permutation))


def _compose(left: list[int], right: list[int]) -> list[int]:
    """Return left o right for zero-based permutation mappings."""

    return [left[right[index]] for index in range(len(left))]


def _inverse_permutation(permutation: list[int]) -> list[int]:
    inverse = [0] * len(permutation)
    for index, value in enumerate(permutation):
        inverse[value] = index
    return inverse


def _conjugate_permutation(permutation: list[int], relabeling: list[int]) -> list[int]:
    inverse = _inverse_permutation(relabeling)
    return _compose(_compose(relabeling, permutation), inverse)


def _cycle_lengths(permutation: list[int]) -> list[int]:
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


def _power_fix(permutation: list[int], exponent: int) -> int:
    current = _identity_permutation(len(permutation))
    for _ in range(exponent):
        current = _compose(permutation, current)
    return _fixed_points(current)


def _random_cyclic_action(
    rng: random.Random,
    n: int,
    point_count: int | None = None,
) -> list[int]:
    if point_count is None:
        point_count = n
    divisors = [value for value in range(1, n + 1) if n % value == 0]
    possible = [False] * (point_count + 1)
    possible[0] = True
    for total in range(1, point_count + 1):
        possible[total] = any(
            divisor <= total and possible[total - divisor] for divisor in divisors
        )
    if not possible[point_count]:
        raise ValueError("point count cannot be built from C_n orbit sizes")
    points = list(range(point_count))
    rng.shuffle(points)
    mapping = list(range(point_count))
    position = 0
    remaining = point_count
    while remaining:
        choices = [
            divisor
            for divisor in divisors
            if divisor <= remaining and possible[remaining - divisor]
        ]
        length = rng.choice(choices)
        cycle = points[position : position + length]
        for index, point in enumerate(cycle):
            mapping[point] = cycle[(index + 1) % length]
        position += length
        remaining -= length
    return mapping


def _random_permutation(rng: random.Random, n: int) -> list[int]:
    permutation = list(range(n))
    rng.shuffle(permutation)
    return permutation


def _dn_data(n: int) -> dict[str, Any]:
    if n == 3:
        class_names = ["1", "r", "s"]
        class_sizes = [1, 2, 3]
        representatives: list[Any] = [
            [0, 1, 2],
            [1, 2, 0],
            [0, 2, 1],
        ]
        irreps = [
            {"name": "trivial", "values": [1, 1, 1]},
            {"name": "chi_s", "values": [1, 1, -1]},
            {"name": "E_1", "values": [2, -1, 0]},
        ]
    elif n == 4:
        class_names = ["1", "r", "r^2", "s", "rs"]
        class_sizes = [1, 2, 1, 2, 2]
        representatives = [
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [0, 3, 2, 1],
            [1, 0, 3, 2],
        ]
        irreps = [
            {"name": "trivial", "values": [1, 1, 1, 1, 1]},
            {"name": "chi_r", "values": [1, -1, 1, 1, -1]},
            {"name": "chi_s", "values": [1, 1, 1, -1, -1]},
            {"name": "chi_rs", "values": [1, -1, 1, -1, 1]},
            {"name": "E_1", "values": [2, 0, -2, 0, 0]},
        ]
    elif n == 6:
        class_names = ["1", "r", "r^2", "r^3", "s", "rs"]
        class_sizes = [1, 2, 2, 1, 3, 3]
        representatives = [
            [0, 1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5, 0],
            [2, 3, 4, 5, 0, 1],
            [3, 4, 5, 0, 1, 2],
            [0, 5, 4, 3, 2, 1],
            [1, 0, 5, 4, 3, 2],
        ]
        irreps = [
            {"name": "trivial", "values": [1, 1, 1, 1, 1, 1]},
            {"name": "chi_r", "values": [1, -1, 1, -1, 1, -1]},
            {"name": "chi_s", "values": [1, 1, 1, 1, -1, -1]},
            {"name": "chi_rs", "values": [1, -1, 1, -1, -1, 1]},
            {"name": "E_1", "values": [2, 1, -1, -2, 0, 0]},
            {"name": "E_2", "values": [2, -1, -1, 2, 0, 0]},
        ]
    else:
        raise ValueError("unsupported dihedral order")
    return {
        "group": f"D{n}",
        "order": 2 * n,
        "class_names": class_names,
        "class_sizes": class_sizes,
        "representatives": representatives,
        "irreps": irreps,
        "class_representative_permutations": representatives,
    }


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
        "class_representative_permutations": [
            [0, 1, 2],
            [1, 0, 2],
            [1, 2, 0],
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
        "class_representative_permutations": [
            [0, 1, 2, 3],
            [1, 0, 2, 3],
            [1, 0, 3, 2],
            [1, 2, 0, 3],
            [1, 2, 3, 0],
        ],
    }


def _noncyclic_data(group: str, n: int | None) -> dict[str, Any]:
    if group == "D":
        if n is None:
            raise ValueError("dihedral group requires n")
        return _dn_data(n)
    if group == "S3":
        return _s3_data()
    if group == "S4":
        return _s4_data()
    raise ValueError("unknown noncyclic group")


def _cyclotomic_power_basis(n: int) -> tuple[list[list[int]], int]:
    """Exact basis powers of zeta_n in Z[x]/Phi_n(x)."""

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


def _exact_cyclic_multiplicities(character_values: list[int], n: int) -> list[int]:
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
            raise ValueError("cyclic multiplicity is not integral")
        constant = total[0] // n
        if any(total[basis_index] for basis_index in range(1, phi)):
            raise ValueError("cyclic multiplicity has a non-rational component")
        multiplicities.append(constant)
    return multiplicities


def _sympy_cyclic_multiplicities(character_values: list[int], n: int) -> list[int]:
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
            raise ValueError("root-of-unity multiplicity did not simplify to an integer")
        result.append(int(simplified))
    return result


def _reconstruct_cyclic_character(
    multiplicities: list[int],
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
            raise ValueError("cyclic character reconstruction left the rational subfield")
        values.append(total[0])
    return values


def _cyclic_permutation_multiplicities(
    permutation: list[int],
    n: int,
) -> list[int]:
    multiplicities = [0] * n
    for length in _cycle_lengths(permutation):
        for index in range(n):
            if (index * length) % n == 0:
                multiplicities[index] += 1
    return multiplicities


def _cyclic_tensor_multiplicities(
    first: list[int],
    second: list[int],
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
    if len(classes) != len(character_values) or len(classes) != len(class_sizes):
        raise ValueError("class data and character values have different lengths")
    norm_numerator = sum(
        size * value * value for size, value in zip(class_sizes, character_values, strict=True)
    )
    if norm_numerator % group_order:
        raise ValueError("character norm is not an integer")
    norm = norm_numerator // group_order
    multiplicity_norm = sum(multiplicity * multiplicity for _, multiplicity in decomposition)
    if norm != multiplicity_norm:
        raise ValueError("decomposition does not reproduce the character norm")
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


def _cyclic_character(
    mode: str,
    n: int,
    first: list[int],
    second: list[int] | None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if mode == "permutation_character":
        character_values = [_power_fix(first, exponent) for exponent in range(n)]
        multiplicities = _cyclic_permutation_multiplicities(first, n)
    else:
        if second is None:
            raise ValueError("tensor character requires a second permutation")
        character_values = [
            _power_fix(first, exponent) * _power_fix(second, exponent) for exponent in range(n)
        ]
        multiplicities = _cyclic_tensor_multiplicities(first, second, n)
    exact_multiplicities = _exact_cyclic_multiplicities(character_values, n)
    if multiplicities != exact_multiplicities:
        raise ValueError("cycle formula and exact root sum disagree")
    if mode == "tensor_character" and n <= 8:
        try:
            sympy_multiplicities = _sympy_cyclic_multiplicities(character_values, n)
        except ValueError:
            sympy_multiplicities = None
        if sympy_multiplicities is not None and sympy_multiplicities != exact_multiplicities:
            raise ValueError("SymPy root sum disagrees with exact cyclotomic reduction")
    if any(value < 0 for value in multiplicities):
        raise ValueError("character has a negative irreducible multiplicity")
    if _reconstruct_cyclic_character(multiplicities, n) != character_values:
        raise ValueError("cyclic decomposition does not reconstruct character values")
    decomposition = [
        [f"chi_{index}", multiplicity]
        for index, multiplicity in enumerate(multiplicities)
        if multiplicity > 0
    ]
    classes = [str(index) for index in range(n)]
    representatives = list(range(n))
    return _character_answer_and_steps(
        group=f"C{n}",
        classes=classes,
        representatives=representatives,
        class_sizes=[1] * n,
        character_values=character_values,
        decomposition=decomposition,
        group_order=n,
    )


def _noncyclic_character(
    mode: str,
    data: dict[str, Any],
    first: list[int],
    second: list[int] | None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    representatives = data["class_representative_permutations"]
    first_values = [
        _fixed_points(_conjugate_permutation(representative, first))
        for representative in representatives
    ]
    if mode == "permutation_character":
        character_values = first_values
    else:
        if second is None:
            raise ValueError("tensor character requires a second permutation")
        second_values = [
            _fixed_points(_conjugate_permutation(representative, second))
            for representative in representatives
        ]
        character_values = [
            left * right for left, right in zip(first_values, second_values, strict=True)
        ]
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
            raise ValueError("irreducible multiplicity is not an integer")
        multiplicity = numerator // data["order"]
        if multiplicity < 0:
            raise ValueError("character has a negative irreducible multiplicity")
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
    if reconstructed != character_values:
        raise ValueError("character table decomposition failed to reconstruct values")
    return _character_answer_and_steps(
        group=data["group"],
        classes=list(data["class_names"]),
        representatives=list(data["representatives"]),
        class_sizes=list(data["class_sizes"]),
        character_values=character_values,
        decomposition=decomposition,
        group_order=data["order"],
    )


def _character_answer(
    mode: str,
    group_kind: str,
    n: int | None,
    first: list[int],
    second: list[int] | None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    if group_kind == "C":
        if n is None:
            raise ValueError("cyclic group requires n")
        return _cyclic_character(mode, n, first, second)
    return _noncyclic_character(mode, _noncyclic_data(group_kind, n), first, second)


def _build_character_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    mode = _CHARACTER_MODES[0 if difficulty <= 5 else 1]
    point_count: int | None = None
    if difficulty <= 3:
        group_kind = rng.choice(("C", "D", "S3", "S4"))
        if group_kind == "C":
            n = rng.randint(2, 6)
        elif group_kind == "D":
            n = rng.choice((3, 4, 6))
        else:
            n = 3 if group_kind == "S3" else 4
    elif difficulty <= 7:
        group_kind = rng.choice(("C", "D", "S4"))
        if group_kind == "C":
            n = rng.randint(5, min(12, 4 + difficulty))
        elif group_kind == "D":
            n = rng.choice((3, 4, 6))
        else:
            n = 4
    else:
        group_kind = "C"
        n = rng.choice((24, 36, 48, 60))
        point_count = n * rng.randint(1, 3)
    if group_kind == "C":
        if point_count is None:
            point_count = n
        first = _random_cyclic_action(rng, n, point_count)
        second = _random_cyclic_action(rng, n, point_count) if mode == "tensor_character" else None
        group = f"C{n}"
    elif group_kind == "D":
        first = list(range(n))
        second = list(range(n)) if mode == "tensor_character" else None
        group = f"D{n}"
    else:
        first = list(range(n))
        second = list(range(n)) if mode == "tensor_character" else None
        group = group_kind
    inputs: dict[str, Any] = {"mode": mode, "group": group, "n": n, "pi": first}
    if group_kind == "C":
        inputs["point_count"] = point_count
    if second is not None:
        inputs["sigma"] = second
    answer, steps = _character_answer(mode, group_kind, n, first, second)
    spec = {
        "spec_version": 1,
        "task_type": "character_theory",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_CHARACTER_ANSWER_FIELDS),
        },
    }
    if group_kind == "C" and mode == "tensor_character":
        action_key = f"character_values={tuple(answer['character_values'])}"
    elif group_kind == "C":
        first_cycles = tuple(sorted(_cycle_lengths(first)))
        action_key = f"cycles={first_cycles}"
    else:
        action_key = "natural"
    return (
        spec,
        json_answer(answer),
        steps,
        f"character_theory:mode={mode}:group={group}:{action_key}",
    )


def _character_table_text(data: dict[str, Any]) -> str:
    rows = [f"{irrep['name']}: {irrep['values']}" for irrep in data["irreps"]]
    return (
        f"classes {data['class_names']} with sizes {data['class_sizes']}; "
        f"irreducible rows in order: {'; '.join(rows)}"
    )


def _character_prompt(spec: dict[str, Any], *, word: bool) -> str:
    values = spec["inputs"]
    mode = values["mode"]
    group = values["group"]
    pi = values["pi"]
    if group.startswith("C"):
        n = values["n"]
        action = (
            f"C_{n} acts on {values['point_count']} points by letting class k "
            f"act as pi^k, where pi = {pi}; pi^{n} is the identity. The "
            f"conjugacy classes are the singleton classes 0,1,...,{n - 1}. The "
            "irreducible characters are chi_j(k) = exp(2*pi*i*j*k/n), named "
            "chi_0, chi_1, ..., chi_(n-1)."
        )
        table_text = "Use the cycle-length formula for the permutation character."
        if mode == "tensor_character":
            action += (
                f" The second action uses sigma = {values['sigma']}, acting by sigma^k in class k."
            )
            table_text = (
                "For the tensor character multiply the two fixed-point values "
                "in each class, then use exact roots-of-unity orthogonality."
            )
    else:
        data = _noncyclic_data(
            "D" if group.startswith("D") else group,
            values["n"] if group.startswith("D") else None,
        )
        n = values["n"]
        action = (
            f"{group} acts in its natural degree-{n} permutation representation. "
            f"The permutation pi = {pi} relabels the points, so the fixed-point "
            "character is evaluated on pi*rho(g)*pi^(-1) for class "
            "representatives rho(g); conjugation preserves fixed-point counts. "
            "The explicit integer character table is as follows: "
            f"{_character_table_text(data)}."
        )
        if mode == "tensor_character":
            action += (
                f" The second relabelled action uses sigma = {values['sigma']}; "
                "multiply the two fixed-point values class by class."
            )
        table_text = "Decompose with the displayed integer character table."
    if word:
        opening = (
            "A symmetry-classification report needs the character data of a "
            f"finite group action. {action} "
        )
    else:
        opening = f"Let G = {group} with the following finite group action. {action} "
    return (
        f"{opening}For mode={mode!r}, compute the fixed-point character on every "
        f"conjugacy class, its squared norm, and its irreducible decomposition. "
        f"{table_text} {_CHARACTER_OUTPUT_CONVENTION}"
    )


@register_generator
class CharacterTheoryGenerator(L3SpecGenerator):
    generator_id = "msc20_character_theory_v1"
    verifier_id = "msc20_character_theory_verifier_v1"
    msc_codes = ("20C15",)
    msc_primary = "20"
    branch_name = "representation_theory_character_theory"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc20_character_theory_family"
    seed_scope = "msc20_character_theory_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _build_character_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _character_prompt(spec, word=False)


@register_generator
class CharacterTheoryWordProblemGenerator(CharacterTheoryGenerator):
    generator_id = "msc20_character_theory_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _character_prompt(spec, word=True)
