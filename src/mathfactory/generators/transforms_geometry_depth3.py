from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


def _term_value(terms: list[list[object]], x: int, y: int) -> Fraction:
    total = Fraction(0)
    for coefficient, (x_power, y_power) in terms:
        total += Fraction(coefficient) * x**x_power * y**y_power
    return total


def _derivative(terms: list[list[object]], axis: int) -> list[list[object]]:
    result = []
    for coefficient, powers in terms:
        powers = list(powers)
        power = powers[axis]
        if power == 0:
            continue
        coefficient = Fraction(coefficient) * power
        powers[axis] -= 1
        result.append([coefficient, powers])
    return result


def _cross(origin: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def _convex_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    unique = sorted(set(points))
    if len(unique) <= 1:
        return unique
    lower: list[tuple[int, int]] = []
    for point in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[int, int]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _twice_area(vertices: list[tuple[int, int]]) -> int:
    return abs(
        sum(
            vertices[index][0] * vertices[(index + 1) % len(vertices)][1]
            - vertices[(index + 1) % len(vertices)][0] * vertices[index][1]
            for index in range(len(vertices))
        )
    )


def _boundary_count(vertices: list[tuple[int, int]]) -> int:
    total = 0
    for index, (x_value, y_value) in enumerate(vertices):
        next_x, next_y = vertices[(index + 1) % len(vertices)]
        total += math.gcd(abs(next_x - x_value), abs(next_y - y_value))
    return total


def _ehrhart_count(twice_area: int, boundary: int, dilation: int) -> int:
    return (dilation * dilation * twice_area + dilation * boundary + 2) // 2


def _polynomial_text(terms: list[list[object]]) -> str:
    rendered: list[str] = []
    for raw_coefficient, raw_powers in terms:
        coefficient = Fraction(raw_coefficient)
        if coefficient == 0:
            continue
        x_power, y_power = (int(value) for value in raw_powers)
        factors = []
        if x_power:
            factors.append("x" if x_power == 1 else f"x^{x_power}")
        if y_power:
            factors.append("y" if y_power == 1 else f"y^{y_power}")
        monomial = "*".join(factors) or "1"
        if monomial == "1":
            rendered.append(fraction_text(coefficient))
        elif coefficient == 1:
            rendered.append(monomial)
        elif coefficient == -1:
            rendered.append(f"-{monomial}")
        else:
            rendered.append(f"{fraction_text(coefficient)}*{monomial}")
    if not rendered:
        return "0"
    result = rendered[0]
    for term in rendered[1:]:
        if term.startswith("-"):
            result += f" - {term[1:]}"
        else:
            result += f" + {term}"
    return result


def _metric_description(values: dict[str, Any]) -> str:
    if values["mode"] == "warped":
        return f"f(x,y) = {_polynomial_text(values['f_terms'])}, E(x,y) = 1, and G(x,y) = f(x,y)^2"
    return (
        f"E(x,y) = {_polynomial_text(values['E_terms'])} and "
        f"G(x,y) = {_polynomial_text(values['G_terms'])}"
    )


def _multiply_terms(
    first: list[list[object]],
    second: list[list[object]],
) -> list[list[object]]:
    products: dict[tuple[int, int], Fraction] = {}
    for first_coefficient, (first_x, first_y) in first:
        for second_coefficient, (second_x, second_y) in second:
            key = (first_x + second_x, first_y + second_y)
            products[key] = products.get(key, Fraction(0)) + Fraction(first_coefficient) * Fraction(
                second_coefficient
            )
    return [
        [coefficient, [x_power, y_power]]
        for (x_power, y_power), coefficient in sorted(products.items())
        if coefficient
    ]


def _matrix_text(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


@register_generator
class HaarWaveletGenerator(L3SpecGenerator):
    generator_id = "msc42_haar_wavelet_v1"
    verifier_id = "msc42_haar_wavelet_verifier_v1"
    msc_codes = ("42C05",)
    msc_primary = "42"
    branch_name = "harmonic_analysis_wavelets"
    framing_type = "symbolic"
    structure_family = "msc42_haar_wavelet_family"
    seed_scope = "msc42_haar_wavelet_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        level_count = 1 + difficulty // 2
        length = 2**level_count
        bound = 3 + 3 * difficulty
        vector = [rng.randint(-bound, bound) for _ in range(length)]
        current = [Fraction(value) for value in vector]
        levels: list[list[Fraction]] = []
        for _ in range(level_count):
            averages = []
            details = []
            for index in range(0, len(current), 2):
                averages.append((current[index] + current[index + 1]) / 2)
                details.append((current[index] - current[index + 1]) / 2)
            levels.append(details)
            current = averages
        approximation = current[0]
        reconstructed = [approximation]
        for details in reversed(levels):
            next_values = []
            for average, detail in zip(reconstructed, details, strict=True):
                next_values.extend((average + detail, average - detail))
            reconstructed = next_values
        original_energy = sum((value * value for value in vector), Fraction(0))
        transform_energy = (2**level_count) * approximation * approximation
        for level, details in enumerate(levels, start=1):
            transform_energy += (2**level) * sum(
                (detail * detail for detail in details),
                Fraction(0),
            )
        answer = {
            "levels": [[fraction_text(value) for value in level] for level in levels],
            "approximation": fraction_text(approximation),
            "reconstructed": [fraction_text(value) for value in reconstructed],
            "original_energy": fraction_text(original_energy),
            "weighted_transform_energy": fraction_text(transform_energy),
            "parseval_holds": original_energy == transform_energy,
        }
        spec = {
            "spec_version": 1,
            "task_type": "haar_wavelet",
            "inputs": {"vector": vector},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "levels",
                    "approximation",
                    "reconstructed",
                    "original_energy",
                    "weighted_transform_energy",
                    "parseval_holds",
                ],
            },
        }
        steps = (
            step_text(
                "decomposition_levels",
                levels=answer["levels"],
                approximation=answer["approximation"],
            ),
            step_text("reconstruction", value=answer["reconstructed"]),
            step_text(
                "parseval_energy",
                original=answer["original_energy"],
                transformed=answer["weighted_transform_energy"],
                holds=answer["parseval_holds"],
            ),
        )
        structure_key = f"haar_wavelet:vector={tuple(vector)}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Apply the exact unnormalized Haar transform to the dyadic vector "
            f"{values['vector']}. At each level pair adjacent entries "
            "(x_even,x_odd), replace them by the average a=(x_even+x_odd)/2 "
            "and detail d=(x_even-x_odd)/2, and recurse on the averages. Report "
            "levels from finest (level 1) to coarsest, the final approximation, "
            "and the exact inverse reconstruction. Also verify the Parseval "
            "identity original_energy = 2^k*a^2 + sum_(level=1..k) "
            "2^level*sum(d^2). Return a JSON object with keys levels, "
            "approximation, reconstructed, original_energy, "
            "weighted_transform_energy, and parseval_holds."
        )


@register_generator
class HaarWaveletWordProblemGenerator(HaarWaveletGenerator):
    generator_id = "msc42_haar_wavelet_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A dyadic signal "
            f"{values['vector']} is compressed with exact rational Haar "
            "averages and details. Pair adjacent entries, form "
            "a=(even+odd)/2 and d=(even-odd)/2, and repeat on the averages. "
            "Return levels from finest to coarsest, the final approximation, "
            "the inverse-reconstructed signal, original_energy, "
            "weighted_transform_energy = 2^k*a^2 + sum 2^level*sum(d^2), and "
            "parseval_holds. Use exact rational strings."
        )


@register_generator
class LatticePolytopeGenerator(L3SpecGenerator):
    generator_id = "msc52_lattice_polytope_v1"
    verifier_id = "msc52_lattice_polytope_verifier_v1"
    msc_codes = ("52B20",)
    msc_primary = "52"
    branch_name = "convex_discrete_geometry"
    framing_type = "symbolic"
    structure_family = "msc52_lattice_polytope_family"
    seed_scope = "msc52_lattice_polytope_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = ("rectangle", "right_triangle", "convex_hull")[rng.randrange(3)]
        bound = 3 + 2 * difficulty
        if mode == "rectangle":
            width = rng.randint(1, bound)
            height = rng.randint(1, bound)
            vertices = [(0, 0), (width, 0), (width, height), (0, height)]
            inputs = {"mode": mode, "width": width, "height": height}
        elif mode == "right_triangle":
            base = rng.randint(1, bound)
            height = rng.randint(1, bound)
            vertices = [(0, 0), (base, 0), (0, height)]
            inputs = {"mode": mode, "base": base, "height": height}
        else:
            point_count = 4 + difficulty // 3
            for _ in range(100):
                points = [
                    (rng.randint(-bound, bound), rng.randint(-bound, bound))
                    for _ in range(point_count)
                ]
                vertices = _convex_hull(points)
                if len(vertices) >= 3 and _twice_area(vertices) > 0:
                    break
            else:
                points = [(0, 0), (bound, 0), (0, bound)]
                vertices = _convex_hull(points)
            inputs = {
                "mode": mode,
                "points": [list(point) for point in points],
            }
        twice_area = _twice_area(vertices)
        boundary = _boundary_count(vertices)
        interior = (twice_area - boundary + 2) // 2
        ehrhart = [_ehrhart_count(twice_area, boundary, dilation) for dilation in (1, 2, 3)]
        answer = {
            "vertices": [list(vertex) for vertex in vertices],
            "twice_area": twice_area,
            "boundary_lattice_count": boundary,
            "interior_lattice_count": interior,
            "pick_holds": True,
            "ehrhart_counts": ehrhart,
        }
        spec = {
            "spec_version": 1,
            "task_type": "lattice_polytope",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "vertices",
                    "twice_area",
                    "boundary_lattice_count",
                    "interior_lattice_count",
                    "pick_holds",
                    "ehrhart_counts",
                ],
            },
        }
        steps = (
            step_text(
                "hull_vertices",
                value=[list(vertex) for vertex in vertices],
            ),
            step_text(
                "shoelace_area",
                twice_area=twice_area,
                boundary_lattice_count=boundary,
            ),
            step_text(
                "pick_theorem",
                interior_lattice_count=interior,
                pick_holds=True,
            ),
            step_text("ehrhart", counts=ehrhart),
        )
        structure_key = f"lattice_polytope:{json_answer(inputs)}"
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _lattice_description(values: dict[str, Any]) -> str:
        if values["mode"] == "rectangle":
            width = values["width"]
            height = values["height"]
            return (
                f"the rectangle with vertices (0,0), ({width},0), "
                f"({width},{height}), and (0,{height})"
            )
        if values["mode"] == "right_triangle":
            base = values["base"]
            height = values["height"]
            return f"the right triangle with vertices (0,0), ({base},0), and (0,{height})"
        points = ", ".join(f"({x},{y})" for x, y in values["points"])
        return f"the convex hull of the lattice points {points}"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Consider {self._lattice_description(values)}. Compute its vertices "
            "in counterclockwise order without repeating the first vertex, "
            "twice_area (the absolute shoelace numerator, so twice_area = 2*Area), "
            "boundary_lattice_count B = sum gcd(|dx|,|dy|) over edges, "
            "interior_lattice_count I via Pick's theorem A = I + B/2 - 1, and "
            "Ehrhart counts L(tP)=t^2*A+t*B/2+1 for t=1,2,3. Return a JSON "
            "object with keys vertices, twice_area, boundary_lattice_count, "
            "interior_lattice_count, pick_holds, and ehrhart_counts."
        )


@register_generator
class LatticePolytopeWordProblemGenerator(LatticePolytopeGenerator):
    generator_id = "msc52_lattice_polytope_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A lattice polygon is described by "
            f"{self._lattice_description(values)}. Find its counterclockwise "
            "vertices, twice_area, boundary lattice count B, interior lattice "
            "count I using Pick's theorem, and Ehrhart counts for dilations "
            "t=1,2,3. Return JSON with keys vertices, twice_area, "
            "boundary_lattice_count, interior_lattice_count, pick_holds, and "
            "ehrhart_counts."
        )


@register_generator
class RiemannianMetricGenerator(L3SpecGenerator):
    generator_id = "msc53_riemannian_metric_v1"
    verifier_id = "msc53_riemannian_metric_verifier_v1"
    msc_codes = ("53C20",)
    msc_primary = "53"
    branch_name = "differential_geometry_riemannian"
    framing_type = "symbolic"
    structure_family = "msc53_riemannian_metric_family"
    seed_scope = "msc53_riemannian_metric_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = ("diagonal", "warped")[rng.randrange(2)]
        bound = 1 + difficulty
        point = (
            rng.randint(-3 - difficulty, 3 + difficulty),
            rng.randint(-3 - difficulty, 3 + difficulty),
        )
        if mode == "diagonal":
            e_terms = [
                [1, [0, 0]],
                [rng.randint(0, bound), [2, 0]],
                [rng.randint(0, bound), [0, 2]],
                [rng.randint(0, bound), [2, 2]],
            ]
            g_terms = [
                [1, [0, 0]],
                [rng.randint(0, bound), [2, 0]],
                [rng.randint(0, bound), [0, 2]],
                [rng.randint(0, bound), [2, 2]],
            ]
            inputs = {
                "mode": mode,
                "point": list(point),
                "E_terms": e_terms,
                "G_terms": g_terms,
            }
        else:
            f_terms = [
                [1, [0, 0]],
                [rng.randint(0, bound), [2, 0]],
                [rng.randint(0, bound), [0, 2]],
            ]
            e_terms = [[1, [0, 0]]]
            g_terms = _multiply_terms(f_terms, f_terms)
            inputs = {
                "mode": mode,
                "point": list(point),
                "f_terms": f_terms,
            }
        e_value = _term_value(e_terms, *point)
        g_value = _term_value(g_terms, *point)
        e_x = _term_value(_derivative(e_terms, 0), *point)
        e_y = _term_value(_derivative(e_terms, 1), *point)
        g_x = _term_value(_derivative(g_terms, 0), *point)
        g_y = _term_value(_derivative(g_terms, 1), *point)
        metric = [[e_value, Fraction(0)], [Fraction(0), g_value]]
        inverse = [[1 / e_value, Fraction(0)], [Fraction(0), 1 / g_value]]
        gamma_x = [
            [e_x / (2 * e_value), e_y / (2 * e_value)],
            [e_y / (2 * e_value), -g_x / (2 * e_value)],
        ]
        gamma_y = [
            [-e_y / (2 * g_value), g_x / (2 * g_value)],
            [g_x / (2 * g_value), g_y / (2 * g_value)],
        ]
        answer = {
            "metric": _matrix_text(metric),
            "inverse_metric": _matrix_text(inverse),
            "christoffel_first": _matrix_text(gamma_x),
            "christoffel_second": _matrix_text(gamma_y),
            "evaluation_point": list(point),
        }
        spec = {
            "spec_version": 1,
            "task_type": "riemannian_metric",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "metric",
                    "inverse_metric",
                    "christoffel_first",
                    "christoffel_second",
                    "evaluation_point",
                ],
            },
        }
        steps = (
            step_text(
                "metric_derivatives",
                E=fraction_text(e_value),
                G=fraction_text(g_value),
                E_x=fraction_text(e_x),
                E_y=fraction_text(e_y),
                G_x=fraction_text(g_x),
                G_y=fraction_text(g_y),
            ),
            step_text("inverse_metric", value=answer["inverse_metric"]),
            step_text(
                "christoffel_symbols",
                first=answer["christoffel_first"],
                second=answer["christoffel_second"],
            ),
        )
        structure_key = f"riemannian_metric:{json_answer(inputs)}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "On R^2 with coordinates (x,y), let "
            f"{_metric_description(values)}. At the point "
            f"({values['point'][0]},{values['point'][1]}), consider the "
            "diagonal metric g = diag(E,G). Compute the metric, its inverse, "
            "and the Christoffel symbols using Gamma^x_xx=E_x/(2E), "
            "Gamma^x_xy=E_y/(2E), Gamma^x_yy=-G_x/(2E), "
            "Gamma^y_xx=-E_y/(2G), Gamma^y_xy=G_x/(2G), and "
            "Gamma^y_yy=G_y/(2G). Return a JSON object with keys metric, "
            "inverse_metric, christoffel_first (Gamma^x), "
            "christoffel_second (Gamma^y), and evaluation_point."
        )


@register_generator
class RiemannianMetricWordProblemGenerator(RiemannianMetricGenerator):
    generator_id = "msc53_riemannian_metric_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A two-dimensional surface has a diagonal metric g=diag(E,G), "
            f"where {_metric_description(values)}. At the point "
            f"({values['point'][0]},{values['point'][1]}), compute the metric, "
            "its inverse, and both Christoffel matrices using "
            "Gamma^x_xx=E_x/(2E), Gamma^x_xy=E_y/(2E), "
            "Gamma^x_yy=-G_x/(2E), Gamma^y_xx=-E_y/(2G), "
            "Gamma^y_xy=G_x/(2G), and Gamma^y_yy=G_y/(2G). Return JSON with "
            "keys metric, inverse_metric, christoffel_first, "
            "christoffel_second, and evaluation_point."
        )
