from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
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


def _matrix_text(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _validate_terms(value: object, *, label: str) -> list[list[object]]:
    if not isinstance(value, list) or not 1 <= len(value) <= 30:
        raise CandidateParseError(f"{label} must be a nonempty term list")
    terms = []
    for term in value:
        if not isinstance(term, list) or len(term) != 2:
            raise CandidateParseError(f"invalid {label} term")
        coefficient, powers = term
        if (
            isinstance(coefficient, bool)
            or not isinstance(coefficient, int)
            or abs(coefficient) > 500
            or not isinstance(powers, list)
            or len(powers) != 2
            or any(
                isinstance(power, bool) or not isinstance(power, int) or not 0 <= power <= 8
                for power in powers
            )
        ):
            raise CandidateParseError(f"invalid {label} coefficient or powers")
        terms.append([coefficient, powers])
    return terms


@register_verifier
class HaarWaveletVerifier(L3SpecVerifierBase):
    verifier_id = "msc42_haar_wavelet_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "haar_wavelet":
            raise CandidateParseError("unexpected task_type for Haar verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        vector = inputs.get("vector")
        if (
            not isinstance(vector, list)
            or len(vector) < 2
            or len(vector) > 64
            or len(vector) & (len(vector) - 1)
            or any(
                isinstance(value, bool) or not isinstance(value, int) or abs(value) > 1000
                for value in vector
            )
        ):
            raise CandidateParseError("invalid Haar input vector")
        level_count = len(vector).bit_length() - 1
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
        return answer, steps


@register_verifier
class LatticePolytopeVerifier(L3SpecVerifierBase):
    verifier_id = "msc52_lattice_polytope_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "lattice_polytope":
            raise CandidateParseError("unexpected task_type for polytope verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "rectangle":
            width = inputs.get("width")
            height = inputs.get("height")
            if (
                any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (width, height)
                )
                or not 1 <= width <= 1000
                or not 1 <= height <= 1000
            ):
                raise CandidateParseError("invalid rectangle dimensions")
            vertices = [(0, 0), (width, 0), (width, height), (0, height)]
        elif mode == "right_triangle":
            base = inputs.get("base")
            height = inputs.get("height")
            if (
                any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (base, height)
                )
                or not 1 <= base <= 1000
                or not 1 <= height <= 1000
            ):
                raise CandidateParseError("invalid triangle dimensions")
            vertices = [(0, 0), (base, 0), (0, height)]
        elif mode == "convex_hull":
            raw_points = inputs.get("points")
            if not isinstance(raw_points, list) or not 3 <= len(raw_points) <= 10:
                raise CandidateParseError("points must contain 3 to 10 lattice points")
            points = []
            for point in raw_points:
                if (
                    not isinstance(point, list)
                    or len(point) != 2
                    or any(
                        isinstance(value, bool) or not isinstance(value, int) or abs(value) > 100
                        for value in point
                    )
                ):
                    raise CandidateParseError("invalid lattice point")
                points.append((point[0], point[1]))
            vertices = _convex_hull(points)
            if len(vertices) < 3 or _twice_area(vertices) == 0:
                raise CandidateParseError("points do not determine a lattice polygon")
        else:
            raise CandidateParseError("unsupported lattice-polytope mode")
        twice_area = _twice_area(vertices)
        boundary = _boundary_count(vertices)
        if (twice_area - boundary + 2) % 2:
            raise CandidateParseError("Pick theorem parity check failed")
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
        return answer, steps


@register_verifier
class RiemannianMetricVerifier(L3SpecVerifierBase):
    verifier_id = "msc53_riemannian_metric_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "riemannian_metric":
            raise CandidateParseError("unexpected task_type for metric verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        point = inputs.get("point")
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or abs(value) > 100
                for value in point
            )
        ):
            raise CandidateParseError("invalid metric evaluation point")
        if mode == "diagonal":
            e_terms = _validate_terms(inputs.get("E_terms"), label="E_terms")
            g_terms = _validate_terms(inputs.get("G_terms"), label="G_terms")
        elif mode == "warped":
            f_terms = _validate_terms(inputs.get("f_terms"), label="f_terms")
            e_terms = [[1, [0, 0]]]
            g_terms = []
            for first_coefficient, (first_x, first_y) in f_terms:
                for second_coefficient, (second_x, second_y) in f_terms:
                    g_terms.append(
                        [
                            first_coefficient * second_coefficient,
                            [first_x + second_x, first_y + second_y],
                        ]
                    )
        else:
            raise CandidateParseError("unsupported metric mode")
        x_value, y_value = point
        e_value = _term_value(e_terms, x_value, y_value)
        g_value = _term_value(g_terms, x_value, y_value)
        if e_value <= 0 or g_value <= 0:
            raise CandidateParseError("metric must be positive definite at the point")
        e_x = _term_value(_derivative(e_terms, 0), x_value, y_value)
        e_y = _term_value(_derivative(e_terms, 1), x_value, y_value)
        g_x = _term_value(_derivative(g_terms, 0), x_value, y_value)
        g_y = _term_value(_derivative(g_terms, 1), x_value, y_value)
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
        return answer, steps
