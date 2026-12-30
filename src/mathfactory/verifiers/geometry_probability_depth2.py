from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

# Generator maxima are difficulty-scaled: coordinates 50, circle squared radii
# 12500, walk states 200, order-statistic parameters 25, contingency columns 7.
# Verifier bounds leave modest headroom while keeping exact work small.
MAX_COORD = 50
MAX_RADIUS_SQ = 20_000
MAX_WALK_STATES = 200
MAX_P_DENOMINATOR = 1_000_000
MAX_ORDER_PARAMETER = 25
MAX_CONTINGENCY_COLUMNS = 10
MAX_OBSERVED_COUNT = 1_000_000


def _integer(
    value: object,
    *,
    label: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise CandidateParseError(f"{label} is below the supported range")
    if maximum is not None and value > maximum:
        raise CandidateParseError(f"{label} exceeds the supported range")
    return value


def _integer_list(
    value: object,
    *,
    label: str,
    length: int,
    minimum: int | None = None,
    maximum: int | None = None,
) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise CandidateParseError(f"{label} must contain {length} integers")
    return [
        _integer(
            item,
            label=f"{label}[{index}]",
            minimum=minimum,
            maximum=maximum,
        )
        for index, item in enumerate(value)
    ]


def _sorted_intersections(points: list[tuple[int, int]]) -> list[list[int]]:
    return [[x, y] for x, y in sorted(set(points))]


def _order_statistic_cdf(n: int, population: int, k: int, value: int) -> Fraction:
    if value <= 0:
        return Fraction(0)
    if value >= population:
        return Fraction(1)
    success = Fraction(value, population)
    failure = 1 - success
    return sum(
        (
            math.comb(n, count) * success**count * failure ** (n - count)
            for count in range(k, n + 1)
        ),
        Fraction(0),
    )


@register_verifier
class CircleGeometryVerifier(L3SpecVerifierBase):
    verifier_id = "msc51_circle_geometry_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "circle_geometry":
            raise CandidateParseError("unexpected task_type for circle geometry")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "line_circle":
            return self._line_circle(inputs)
        if mode == "circle_circle":
            return self._circle_circle(inputs)
        if mode == "point_line":
            return self._point_line(inputs)
        raise CandidateParseError("unsupported circle geometry mode")

    @staticmethod
    def _line_circle(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        d = _integer(
            inputs.get("d"),
            label="d",
            minimum=-MAX_COORD,
            maximum=MAX_COORD,
        )
        supplied_y = inputs.get("y")
        if inputs.get("radius_sq") is None:
            if supplied_y is None:
                raise CandidateParseError("line-circle inputs need radius_sq or y")
            y_value = _integer(
                supplied_y,
                label="y",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            radius_sq = d * d + y_value * y_value
        else:
            radius_sq = _integer(
                inputs.get("radius_sq"),
                label="radius_sq",
                minimum=1,
                maximum=MAX_RADIUS_SQ,
            )
            if supplied_y is not None:
                y_value = _integer(
                    supplied_y,
                    label="y",
                    minimum=-MAX_COORD,
                    maximum=MAX_COORD,
                )
                if radius_sq != d * d + y_value * y_value:
                    raise CandidateParseError("line-circle construction is inconsistent")
        y_squared = radius_sq - d * d
        if y_squared < 0:
            raise CandidateParseError("line does not meet the circle")
        y_offset = math.isqrt(y_squared)
        if y_offset * y_offset != y_squared or y_offset > MAX_COORD:
            raise CandidateParseError("line-circle intersections are not integral")
        if y_offset == 0:
            intersections = [[d, 0]]
        else:
            intersections = _sorted_intersections([(d, y_offset), (d, -y_offset)])
        center_distance_sq = d * d
        answer = {
            "intersections": intersections,
            "center_to_line_distance_sq": center_distance_sq,
            "radius_sq": radius_sq,
            "intersection_count": len(intersections),
        }
        steps = (
            step_text("geometry_parameters", value=dict(inputs)),
            step_text("distance_squared", value=center_distance_sq),
            step_text("intersections", value=intersections),
        )
        return answer, steps

    @staticmethod
    def _circle_circle(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        center1 = inputs.get("center1", [0, 0])
        if (
            not isinstance(center1, (list, tuple))
            or len(center1) != 2
            or _integer(center1[0], label="center1[0]") != 0
            or _integer(center1[1], label="center1[1]") != 0
        ):
            raise CandidateParseError("first circle must be centered at the origin")
        if inputs.get("center2") is None:
            distance = _integer(
                inputs.get("distance"),
                label="distance",
                minimum=1,
                maximum=MAX_COORD,
            )
            center2 = [distance, 0]
        else:
            center2 = _integer_list(
                inputs.get("center2"),
                label="center2",
                length=2,
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            distance = center2[0]
            if distance < 1 or center2[1] != 0:
                raise CandidateParseError("second center must be (distance, 0)")
        supplied_x = inputs.get("radical_x")
        supplied_y = inputs.get("y")
        if inputs.get("radius_sq1") is None:
            if supplied_x is None or supplied_y is None:
                raise CandidateParseError("circle inputs need radii or radical data")
            radical_x_value = _integer(
                supplied_x,
                label="radical_x",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            y_value = _integer(
                supplied_y,
                label="y",
                minimum=0,
                maximum=MAX_COORD,
            )
            radius_sq1 = radical_x_value * radical_x_value + y_value * y_value
            radius_sq2 = (radical_x_value - distance) ** 2 + y_value * y_value
        else:
            radius_sq1 = _integer(
                inputs.get("radius_sq1"),
                label="radius_sq1",
                minimum=1,
                maximum=MAX_RADIUS_SQ,
            )
            radius_sq2 = _integer(
                inputs.get("radius_sq2"),
                label="radius_sq2",
                minimum=1,
                maximum=MAX_RADIUS_SQ,
            )
        radical_numerator = distance * distance + radius_sq1 - radius_sq2
        radical_x_fraction = Fraction(radical_numerator, 2 * distance)
        if radical_x_fraction.denominator != 1:
            raise CandidateParseError("radical axis is not at an integer x coordinate")
        radical_x = radical_x_fraction.numerator
        if abs(radical_x) > MAX_COORD:
            raise CandidateParseError("radical axis coordinate exceeds the bound")
        if supplied_x is not None:
            expected_x = _integer(
                supplied_x,
                label="radical_x",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            if radical_x != expected_x:
                raise CandidateParseError("circle construction is inconsistent")
        y_squared = radius_sq1 - radical_x * radical_x
        if y_squared < 0:
            raise CandidateParseError("circles do not intersect")
        y_offset = math.isqrt(y_squared)
        if y_offset * y_offset != y_squared or y_offset > MAX_COORD:
            raise CandidateParseError("circle intersections are not integral")
        if supplied_y is not None:
            y_check = _integer(
                supplied_y,
                label="y",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            if abs(y_check) != y_offset:
                raise CandidateParseError("circle construction is inconsistent")
        if y_offset == 0:
            intersections = [[radical_x, 0]]
        else:
            intersections = _sorted_intersections([(radical_x, y_offset), (radical_x, -y_offset)])
        extra_point = _integer_list(
            inputs.get("extra_point", [0, 0]),
            label="extra_point",
            length=2,
            minimum=-MAX_COORD,
            maximum=MAX_COORD,
        )
        radical_axis = [1, 0, -radical_x]
        point_distance_sq = (extra_point[0] - radical_x) ** 2
        answer = {
            "intersections": intersections,
            "radical_axis": radical_axis,
            "radical_axis_point_distance_sq": point_distance_sq,
        }
        steps = (
            step_text("geometry_parameters", value=dict(inputs)),
            step_text("distance_squared", value=point_distance_sq),
            step_text("intersections", value=intersections),
            step_text("radical_axis", value=radical_axis),
        )
        return answer, steps

    @staticmethod
    def _point_line(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if inputs.get("point") is not None:
            px, py = _integer_list(
                inputs.get("point"),
                label="point",
                length=2,
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
        else:
            px = _integer(
                inputs.get("px"),
                label="px",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            py = _integer(
                inputs.get("py"),
                label="py",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
        if inputs.get("line") is not None:
            a, b, c = _integer_list(
                inputs.get("line"),
                label="line",
                length=3,
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
        else:
            a = _integer(
                inputs.get("a"),
                label="a",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            b = _integer(
                inputs.get("b"),
                label="b",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
            c = _integer(
                inputs.get("c"),
                label="c",
                minimum=-MAX_COORD,
                maximum=MAX_COORD,
            )
        denominator = a * a + b * b
        if denominator == 0:
            raise CandidateParseError("line coefficients must not both be zero")
        numerator = a * px + b * py + c
        distance_sq = Fraction(numerator * numerator, denominator)
        answer = {"distance_squared": fraction_text(distance_sq)}
        steps = (
            step_text("geometry_parameters", value=dict(inputs)),
            step_text("distance_squared", value=fraction_text(distance_sq)),
        )
        return answer, steps


@register_verifier
class GamblerRuinVerifier(L3SpecVerifierBase):
    verifier_id = "msc60_gambler_ruin_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "gambler_ruin":
            raise CandidateParseError("unexpected task_type for gambler ruin")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        n_value = _integer(
            inputs.get("N"),
            label="N",
            minimum=2,
            maximum=MAX_WALK_STATES,
        )
        start = _integer(
            inputs.get("i"),
            label="i",
            minimum=1,
            maximum=n_value - 1,
        )
        p = fraction_value(inputs.get("p"), label="p")
        if not 0 < p < 1:
            raise CandidateParseError("p must be strictly between 0 and 1")
        if p.denominator > MAX_P_DENOMINATOR:
            raise CandidateParseError("p denominator exceeds the safe bound")
        if p != Fraction(1, 2) and n_value > 18:
            raise CandidateParseError("biased walks require N at most 18")
        q = 1 - p
        success, expected = self._success_and_expected(n_value, start, p)
        self._check_difference_equations(n_value, p)
        residual_values = self._residual_values(n_value, start, p)
        answer = {
            "success_probability": fraction_text(success),
            "ruin_probability": fraction_text(1 - success),
            "expected_steps": fraction_text(expected),
            "p_equals_half": p == Fraction(1, 2),
        }
        steps = (
            step_text("odds_ratio", value=fraction_text(q / p)),
            step_text("success_probability", value=fraction_text(success)),
            step_text("expected_steps", value=fraction_text(expected)),
            step_text("equation_residuals", value=residual_values),
        )
        return answer, steps

    @staticmethod
    def _success_at(n_value: int, start: int, p: Fraction) -> Fraction:
        if p == Fraction(1, 2):
            return Fraction(start, n_value)
        ratio = (1 - p) / p
        return (1 - ratio**start) / (1 - ratio**n_value)

    @staticmethod
    def _expected_at(n_value: int, start: int, p: Fraction) -> Fraction:
        if p == Fraction(1, 2):
            return Fraction(start * (n_value - start))
        success = GamblerRuinVerifier._success_at(n_value, start, p)
        return (start - n_value * success) / (1 - 2 * p)

    @classmethod
    def _success_and_expected(
        cls,
        n_value: int,
        start: int,
        p: Fraction,
    ) -> tuple[Fraction, Fraction]:
        return (
            cls._success_at(n_value, start, p),
            cls._expected_at(n_value, start, p),
        )

    @classmethod
    def _check_difference_equations(cls, n_value: int, p: Fraction) -> None:
        """Check boundary values and first-step recurrences exactly."""
        q = 1 - p
        if cls._success_at(n_value, 0, p) != 0:
            raise CandidateParseError("success boundary at 0 is invalid")
        if cls._success_at(n_value, n_value, p) != 1:
            raise CandidateParseError("success boundary at N is invalid")
        if cls._expected_at(n_value, 0, p) != 0:
            raise CandidateParseError("expected-step boundary at 0 is invalid")
        if cls._expected_at(n_value, n_value, p) != 0:
            raise CandidateParseError("expected-step boundary at N is invalid")
        for state in range(1, n_value):
            success_here = cls._success_at(n_value, state, p)
            success_next = cls._success_at(n_value, state + 1, p)
            success_previous = cls._success_at(n_value, state - 1, p)
            if success_here != p * success_next + q * success_previous:
                raise CandidateParseError("success recurrence residual is nonzero")
            expected_here = cls._expected_at(n_value, state, p)
            expected_next = cls._expected_at(n_value, state + 1, p)
            expected_previous = cls._expected_at(n_value, state - 1, p)
            if expected_here != 1 + p * expected_next + q * expected_previous:
                raise CandidateParseError("expected-step recurrence residual is nonzero")

    @classmethod
    def _residual_values(
        cls,
        n_value: int,
        start: int,
        p: Fraction,
    ) -> dict[str, str]:
        q = 1 - p
        success_previous = cls._success_at(n_value, start - 1, p)
        success_here = cls._success_at(n_value, start, p)
        success_next = cls._success_at(n_value, start + 1, p)
        expected_previous = cls._expected_at(n_value, start - 1, p)
        expected_here = cls._expected_at(n_value, start, p)
        expected_next = cls._expected_at(n_value, start + 1, p)
        return {
            "success_boundary_0": fraction_text(cls._success_at(n_value, 0, p)),
            "success_boundary_N": fraction_text(cls._success_at(n_value, n_value, p) - 1),
            "success_recurrence": fraction_text(
                success_here - (p * success_next + q * success_previous)
            ),
            "expected_boundary_0": fraction_text(cls._expected_at(n_value, 0, p)),
            "expected_boundary_N": fraction_text(cls._expected_at(n_value, n_value, p)),
            "expected_recurrence": fraction_text(
                expected_here - (1 + p * expected_next + q * expected_previous)
            ),
        }


@register_verifier
class DistributionContingencyVerifier(L3SpecVerifierBase):
    verifier_id = "msc62_distribution_contingency_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "distribution_contingency":
            raise CandidateParseError("unexpected task_type for distribution verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("mode")
        if mode == "order_statistics":
            return self._order_statistics(inputs)
        if mode == "contingency":
            return self._contingency(inputs)
        raise CandidateParseError("unsupported distribution/contingency mode")

    @staticmethod
    def _order_statistics(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        n_draws = _integer(
            inputs.get("n"),
            label="n",
            minimum=1,
            maximum=MAX_ORDER_PARAMETER,
        )
        population = _integer(
            inputs.get("N"),
            label="N",
            minimum=1,
            maximum=MAX_ORDER_PARAMETER,
        )
        k = _integer(
            inputs.get("k"),
            label="k",
            minimum=1,
            maximum=n_draws,
        )
        m_value = _integer(
            inputs.get("m"),
            label="m",
            minimum=0,
            maximum=population,
        )
        x_value = _integer(
            inputs.get("x"),
            label="x",
            minimum=1,
            maximum=population,
        )
        cdf_at_m = _order_statistic_cdf(n_draws, population, k, m_value)
        cdf_at_x = _order_statistic_cdf(n_draws, population, k, x_value)
        cdf_before_x = _order_statistic_cdf(
            n_draws,
            population,
            k,
            x_value - 1,
        )
        mass_at_x = cdf_at_x - cdf_before_x
        expectation = Fraction(0)
        for value in range(1, population + 1):
            expectation += value * (
                _order_statistic_cdf(n_draws, population, k, value)
                - _order_statistic_cdf(n_draws, population, k, value - 1)
            )
        tail_sum = sum(
            (
                1 - _order_statistic_cdf(n_draws, population, k, value)
                for value in range(population)
            ),
            Fraction(0),
        )
        if expectation != tail_sum:
            raise CandidateParseError("order-statistic expectation check failed")
        answer = {
            "distribution_function_at_m": fraction_text(cdf_at_m),
            "kth_expectation": fraction_text(expectation),
            "kth_probability_mass": fraction_text(mass_at_x),
        }
        steps = (
            step_text(
                "distribution_function",
                value=fraction_text(cdf_at_m),
                probability_mass_at_x=fraction_text(mass_at_x),
            ),
            step_text("expectation_sum", value=fraction_text(expectation)),
        )
        return answer, steps

    @staticmethod
    def _contingency(
        inputs: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        raw_observed = inputs.get("observed", inputs.get("counts"))
        if not isinstance(raw_observed, (list, tuple)) or len(raw_observed) != 2:
            raise CandidateParseError("observed counts must have exactly two rows")
        rows: list[list[int]] = []
        column_count: int | None = None
        for row_index, raw_row in enumerate(raw_observed):
            if not isinstance(raw_row, (list, tuple)) or not raw_row:
                raise CandidateParseError("contingency rows must be nonempty lists")
            if column_count is None:
                column_count = len(raw_row)
                if not 2 <= column_count <= MAX_CONTINGENCY_COLUMNS:
                    raise CandidateParseError("contingency column count is unsupported")
            elif len(raw_row) != column_count:
                raise CandidateParseError("contingency rows must have equal length")
            rows.append(
                [
                    _integer(
                        value,
                        label=f"observed[{row_index}][{column}]",
                        minimum=1,
                        maximum=MAX_OBSERVED_COUNT,
                    )
                    for column, value in enumerate(raw_row)
                ]
            )
        assert column_count is not None
        row_totals = [sum(row) for row in rows]
        column_totals = [
            sum(rows[row][column] for row in range(2)) for column in range(column_count)
        ]
        total = sum(row_totals)
        expected_counts = [
            [
                Fraction(row_totals[row] * column_totals[column], total)
                for column in range(column_count)
            ]
            for row in range(2)
        ]
        chi_square = Fraction(0)
        for row in range(2):
            for column in range(column_count):
                expected = expected_counts[row][column]
                chi_square += (Fraction(rows[row][column]) - expected) ** 2 / expected
        identity_chi_square = (
            total
            * sum(
                (
                    Fraction(
                        rows[row][column] * rows[row][column],
                        row_totals[row] * column_totals[column],
                    )
                    for row in range(2)
                    for column in range(column_count)
                ),
                Fraction(0),
            )
            - total
        )
        if chi_square != identity_chi_square:
            raise CandidateParseError("chi-square identity check failed")
        expected_text = [[fraction_text(value) for value in row] for row in expected_counts]
        answer = {
            "row_totals": row_totals,
            "column_totals": column_totals,
            "expected_counts": expected_text,
            "chi_square": fraction_text(chi_square),
            "df": column_count - 1,
        }
        steps = (
            step_text(
                "totals",
                row_totals=row_totals,
                column_totals=column_totals,
                total=total,
            ),
            step_text("expected_counts", value=expected_text),
            step_text(
                "chi_square",
                value=fraction_text(chi_square),
                df=column_count - 1,
            ),
        )
        return answer, steps
