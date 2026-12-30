from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


def _linear_equation_text(a: int, b: int, c: int) -> str:
    terms: list[str] = []
    for coefficient, variable in ((a, "x"), (b, "y")):
        if coefficient == 0:
            continue
        magnitude = abs(coefficient)
        if not terms:
            terms.append(f"{'-' if coefficient < 0 else ''}{magnitude}*{variable}")
        else:
            terms.append(f" {'-' if coefficient < 0 else '+'} {magnitude}*{variable}")
    if c or not terms:
        if not terms:
            return f"{c} = 0"
        terms.append(f" {'-' if c < 0 else '+'} {abs(c)}")
    return "".join(terms) + " = 0"


def _sorted_intersections(points: list[tuple[int, int]]) -> list[list[int]]:
    """Return distinct integer intersection points in lexicographic order."""
    return [[x, y] for x, y in sorted(set(points))]


def _order_statistic_cdf(n: int, population: int, k: int, value: int) -> Fraction:
    """P(X_(k) <= value) for n iid uniform draws from 1..population."""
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


@register_generator
class CircleGeometryGenerator(L3SpecGenerator):
    generator_id = "msc51_circle_geometry_v1"
    verifier_id = "msc51_circle_geometry_verifier_v1"
    msc_codes = ("51N20",)
    msc_primary = "51"
    branch_name = "geometry_circle_geometry"
    framing_type = "symbolic"
    structure_family = "msc51_circle_geometry_family"
    seed_scope = "msc51_circle_geometry_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 5 * difficulty
        mode = ("line_circle", "circle_circle", "point_line")[rng.randrange(3)]
        if mode == "line_circle":
            d = rng.randint(-bound, bound)
            y = rng.randint(1, bound)
            radius_sq = d * d + y * y
            intersections = _sorted_intersections([(d, y), (d, -y)])
            inputs = {"mode": mode, "d": d, "radius_sq": radius_sq}
            answer = {
                "intersections": intersections,
                "center_to_line_distance_sq": d * d,
                "radius_sq": radius_sq,
                "intersection_count": len(intersections),
            }
            steps = (
                step_text("geometry_parameters", value=dict(inputs)),
                step_text("distance_squared", value=d * d),
                step_text("intersections", value=intersections),
            )
            structure_key = f"circle_geometry:mode=line_circle:d={d}:radius_sq={radius_sq}"
        elif mode == "circle_circle":
            distance = rng.randint(1, bound)
            radical_x = rng.randint(-bound, bound)
            y = rng.randint(1, bound)
            radius_sq1 = radical_x * radical_x + y * y
            radius_sq2 = (radical_x - distance) ** 2 + y * y
            extra_point = [rng.randint(-bound, bound), rng.randint(-bound, bound)]
            intersections = _sorted_intersections([(radical_x, y), (radical_x, -y)])
            radical_axis = [1, 0, -radical_x]
            point_distance_sq = (extra_point[0] - radical_x) ** 2
            inputs = {
                "mode": mode,
                "center1": [0, 0],
                "center2": [distance, 0],
                "radius_sq1": radius_sq1,
                "radius_sq2": radius_sq2,
                "extra_point": extra_point,
            }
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
            structure_key = (
                "circle_geometry:mode=circle_circle"
                f":center2={distance}:radius_sq1={radius_sq1}"
                f":radius_sq2={radius_sq2}:extra_point={tuple(extra_point)}"
            )
        else:
            px = rng.randint(-bound, bound)
            py = rng.randint(-bound, bound)
            while True:
                a = rng.randint(-bound, bound)
                b = rng.randint(-bound, bound)
                if a or b:
                    break
            c = rng.randint(-bound, bound)
            numerator = a * px + b * py + c
            denominator = a * a + b * b
            distance_sq = Fraction(numerator * numerator, denominator)
            inputs = {
                "mode": mode,
                "point": [px, py],
                "line": [a, b, c],
            }
            answer = {"distance_squared": fraction_text(distance_sq)}
            steps = (
                step_text("geometry_parameters", value=dict(inputs)),
                step_text("distance_squared", value=fraction_text(distance_sq)),
            )
            structure_key = f"circle_geometry:mode=point_line:point={px, py}:line={a, b, c}"
        spec = {
            "spec_version": 1,
            "task_type": "circle_geometry",
            "inputs": inputs,
            "answer_schema": self._answer_schema(mode),
        }
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _answer_schema(mode: str) -> dict[str, Any]:
        if mode == "line_circle":
            fields = [
                "intersections",
                "center_to_line_distance_sq",
                "radius_sq",
                "intersection_count",
            ]
        elif mode == "circle_circle":
            fields = [
                "intersections",
                "radical_axis",
                "radical_axis_point_distance_sq",
            ]
        else:
            fields = ["distance_squared"]
        return {"kind": "json_object", "fields": fields}

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["mode"]
        if mode == "line_circle":
            return (
                "A circle is centered at the origin (0,0) and has squared radius "
                f"{values['radius_sq']}. Consider the vertical line "
                f"x = {values['d']}. Find every intersection point of the line "
                "and circle, the squared distance from the center to the line, "
                "the squared radius, and the number of distinct intersection "
                "points. Sort intersection points lexicographically by (x,y) "
                "and remove duplicates. Return a JSON object with keys "
                "intersections (a list of [x,y] integer pairs), "
                "center_to_line_distance_sq, radius_sq, and intersection_count."
            )
        if mode == "circle_circle":
            return (
                "Two circles lie in the coordinate plane. The first has center "
                f"(0,0) and squared radius {values['radius_sq1']}; the second "
                f"has center ({values['center2'][0]},0) and squared radius "
                f"{values['radius_sq2']}. Find their intersection points, sorted "
                "lexicographically by (x,y) with duplicates removed. Their "
                "radical axis is the line of points having equal power with "
                "respect to both circles, where the power of a point is its "
                "squared distance from the circle center minus the squared "
                "radius. Write the radical axis as x = constant and encode it "
                "by the coefficient list [1,0,-constant] for "
                "1*x + 0*y + (-constant) = 0. Also compute the squared distance "
                f"from the extra point ({values['extra_point'][0]},"
                f"{values['extra_point'][1]}) to the radical axis. Return a JSON "
                "object with keys intersections, radical_axis, and "
                "radical_axis_point_distance_sq."
            )
        return (
            f"Consider the point ({values['point'][0]},{values['point'][1]}) and "
            f"the line {_linear_equation_text(*values['line'])}. Compute the "
            "squared perpendicular distance from the point to the line using "
            "exact rational arithmetic: for a point (px,py) and line "
            "a*x+b*y+c=0 it is (a*px+b*py+c)^2/(a^2+b^2). Return a JSON object "
            "with key distance_squared."
        )


@register_generator
class CircleGeometryWordProblemGenerator(CircleGeometryGenerator):
    generator_id = "msc51_circle_geometry_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["mode"]
        if mode == "line_circle":
            return (
                "A circular design is centered at the origin with squared "
                f"radius {values['radius_sq']}. A straight vertical wire is "
                f"placed at x = {values['d']}. Find where the wire meets the "
                "circle, the squared distance from the circle's center to the "
                "wire, the squared radius, and how many distinct meeting points "
                "there are. List meeting points as [x,y] pairs sorted "
                "lexicographically by (x,y), without duplicates. Return JSON "
                "with keys intersections, center_to_line_distance_sq, "
                "radius_sq, and intersection_count."
            )
        if mode == "circle_circle":
            return (
                "Two circular regions have centers (0,0) and "
                f"({values['center2'][0]},0), with squared radii "
                f"{values['radius_sq1']} and {values['radius_sq2']}. Find their "
                "intersection points in lexicographic (x,y) order without "
                "duplicates. The radical axis is the line where the power "
                "(squared distance from the center minus squared radius) is "
                "equal for both circles. Since it is vertical here, write "
                "x = constant and encode it as [1,0,-constant]. Compute the "
                "squared distance from the point "
                f"({values['extra_point'][0]},{values['extra_point'][1]}) to "
                "that axis. Return JSON with keys intersections, radical_axis, "
                "and radical_axis_point_distance_sq."
            )
        return (
            "A sensor is located at "
            f"({values['point'][0]},{values['point'][1]}). A straight boundary "
            f"follows {_linear_equation_text(*values['line'])}. Find the squared "
            "perpendicular distance from the sensor to the boundary as an exact "
            "rational, using (a*px+b*py+c)^2/(a^2+b^2) for a point (px,py) and "
            "line a*x+b*y+c=0. Return JSON with key distance_squared."
        )


@register_generator
class GamblerRuinGenerator(L3SpecGenerator):
    generator_id = "msc60_gambler_ruin_v1"
    verifier_id = "msc60_gambler_ruin_verifier_v1"
    msc_codes = ("60G40",)
    msc_primary = "60"
    branch_name = "probability_stochastic_processes"
    framing_type = "symbolic"
    structure_family = "msc60_gambler_ruin_family"
    seed_scope = "msc60_gambler_ruin_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        max_n = 20 + 18 * difficulty
        denominator_bound = min(20, 10 + 5 * difficulty)
        denominator = rng.randint(2, denominator_bound)
        p = Fraction(rng.randint(1, denominator - 1), denominator)
        n_value = rng.randint(3, max_n) if p == Fraction(1, 2) else rng.randint(3, min(18, max_n))
        start = rng.randint(1, n_value - 1)
        q = 1 - p
        success, expected = self._success_and_expected(n_value, start, p)
        ruin = 1 - success
        p_equals_half = p == Fraction(1, 2)
        inputs = {
            "N": n_value,
            "i": start,
            "p": fraction_text(p),
        }
        answer = {
            "success_probability": fraction_text(success),
            "ruin_probability": fraction_text(ruin),
            "expected_steps": fraction_text(expected),
            "p_equals_half": p_equals_half,
        }
        steps = (
            step_text("odds_ratio", value=fraction_text(q / p)),
            step_text("success_probability", value=fraction_text(success)),
            step_text("expected_steps", value=fraction_text(expected)),
            step_text(
                "equation_residuals",
                value=self._residual_values(n_value, start, p),
            ),
        )
        spec = {
            "spec_version": 1,
            "task_type": "gambler_ruin",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "success_probability",
                    "ruin_probability",
                    "expected_steps",
                    "p_equals_half",
                ],
            },
        }
        structure_key = f"gambler_ruin:N={n_value}:i={start}:p={fraction_text(p)}"
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _success_and_expected(
        n_value: int,
        start: int,
        p: Fraction,
    ) -> tuple[Fraction, Fraction]:
        q = 1 - p
        if p == Fraction(1, 2):
            return Fraction(start, n_value), Fraction(start * (n_value - start))
        ratio = q / p
        success = (1 - ratio**start) / (1 - ratio**n_value)
        expected = (start - n_value * success) / (q - p)
        return success, expected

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
        success = GamblerRuinGenerator._success_at(n_value, start, p)
        return (start - n_value * success) / (1 - 2 * p)

    @staticmethod
    def _residual_values(
        n_value: int,
        start: int,
        p: Fraction,
    ) -> dict[str, str]:
        q = 1 - p
        success_prev = GamblerRuinGenerator._success_at(n_value, start - 1, p)
        success_here = GamblerRuinGenerator._success_at(n_value, start, p)
        success_next = GamblerRuinGenerator._success_at(n_value, start + 1, p)
        expected_prev = GamblerRuinGenerator._expected_at(n_value, start - 1, p)
        expected_here = GamblerRuinGenerator._expected_at(n_value, start, p)
        expected_next = GamblerRuinGenerator._expected_at(n_value, start + 1, p)
        return {
            "success_boundary_0": fraction_text(GamblerRuinGenerator._success_at(n_value, 0, p)),
            "success_boundary_N": fraction_text(
                GamblerRuinGenerator._success_at(n_value, n_value, p) - 1
            ),
            "success_recurrence": fraction_text(
                success_here - (p * success_next + q * success_prev)
            ),
            "expected_boundary_0": fraction_text(GamblerRuinGenerator._expected_at(n_value, 0, p)),
            "expected_boundary_N": fraction_text(
                GamblerRuinGenerator._expected_at(n_value, n_value, p)
            ),
            "expected_recurrence": fraction_text(
                expected_here - (1 + p * expected_next + q * expected_prev)
            ),
        }

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A simple random walk moves on the integer states 0,1,...,"
            f"{values['N']}. From state j with 0 < j < {values['N']}, it moves "
            f"to j+1 with probability p = {values['p']} and to j-1 with "
            "probability 1-p. States 0 and "
            f"{values['N']} are absorbing. Starting at i = {values['i']}, "
            "compute the probability of hitting "
            f"{values['N']} before 0 (success_probability), the complementary "
            "ruin probability, and the expected number of steps until "
            "absorption. Write q = 1-p. If p = 1/2, use success = i/N and "
            "expected steps = i*(N-i). Otherwise set r = q/p and use "
            "success = (1-r^i)/(1-r^N), with expected steps = "
            "i/(q-p) - N*success/(q-p). Return a JSON object with keys "
            "success_probability, ruin_probability, expected_steps, and "
            "p_equals_half (a boolean)."
        )


@register_generator
class GamblerRuinWordProblemGenerator(GamblerRuinGenerator):
    generator_id = "msc60_gambler_ruin_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A gambler starts with i = "
            f"{values['i']} tokens. Each round the gambler wins one token with "
            f"probability {values['p']} and loses one token with probability "
            f"1-p, so the fortune performs a simple random walk on 0 through "
            f"{values['N']}. Reaching {values['N']} is success and reaching 0 "
            "is ruin; both are absorbing. Find the exact success probability, "
            "ruin probability, and expected number of rounds until either "
            "boundary is reached. Let q = 1-p. For p = 1/2 use success = i/N "
            "and expected steps = i*(N-i); otherwise with r = q/p use "
            "success = (1-r^i)/(1-r^N) and expected steps = "
            "i/(q-p) - N*success/(q-p). Return JSON with keys "
            "success_probability, ruin_probability, expected_steps, and the "
            "boolean p_equals_half."
        )


@register_generator
class DistributionContingencyGenerator(L3SpecGenerator):
    generator_id = "msc62_distribution_contingency_v1"
    verifier_id = "msc62_distribution_contingency_verifier_v1"
    msc_codes = ("62E10",)
    msc_primary = "62"
    branch_name = "statistics_distribution_contingency"
    framing_type = "symbolic"
    structure_family = "msc62_distribution_contingency_family"
    seed_scope = "msc62_distribution_contingency_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = ("order_statistics", "contingency")[rng.randrange(2)]
        if mode == "order_statistics":
            max_draws = min(25, 5 + 2 * difficulty)
            max_population = min(25, 6 + 2 * difficulty)
            min_draws = min(5, 1 + difficulty // 2)
            n_draws = rng.randint(min_draws, max_draws)
            population = rng.randint(1, max_population)
            k = rng.randint(1, n_draws)
            m_value = rng.randint(1, population)
            x_value = rng.randint(1, population)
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
                cdf_value = _order_statistic_cdf(
                    n_draws,
                    population,
                    k,
                    value,
                )
                cdf_previous = _order_statistic_cdf(
                    n_draws,
                    population,
                    k,
                    value - 1,
                )
                expectation += value * (cdf_value - cdf_previous)
            inputs = {
                "mode": mode,
                "n": n_draws,
                "N": population,
                "k": k,
                "m": m_value,
                "x": x_value,
            }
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
            structure_key = (
                "distribution_contingency:mode=order_statistics"
                f":n={n_draws}:N={population}:k={k}:m={m_value}:x={x_value}"
            )
        else:
            max_columns = min(8, 2 + difficulty // 2)
            column_count = rng.randint(2, max_columns)
            count_bound = 10 + 5 * difficulty
            observed = [
                [rng.randint(1, count_bound) for _ in range(column_count)] for _ in range(2)
            ]
            row_totals = [sum(row) for row in observed]
            column_totals = [
                sum(observed[row][column] for row in range(2)) for column in range(column_count)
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
                    chi_square += (Fraction(observed[row][column]) - expected) ** 2 / expected
            expected_text = [[fraction_text(value) for value in row] for row in expected_counts]
            inputs = {
                "mode": mode,
                "observed": observed,
            }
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
            structure_key = (
                "distribution_contingency:mode=contingency"
                f":observed={tuple(tuple(row) for row in observed)}"
            )
        spec = {
            "spec_version": 1,
            "task_type": "distribution_contingency",
            "inputs": inputs,
            "answer_schema": self._answer_schema(mode),
        }
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _answer_schema(mode: str) -> dict[str, Any]:
        if mode == "order_statistics":
            fields = [
                "distribution_function_at_m",
                "kth_expectation",
                "kth_probability_mass",
            ]
        else:
            fields = [
                "row_totals",
                "column_totals",
                "expected_counts",
                "chi_square",
                "df",
            ]
        return {"kind": "json_object", "fields": fields}

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "order_statistics":
            return (
                f"Draw n = {values['n']} independent values uniformly with "
                f"replacement from {{1,2,...,{values['N']}}}. Let X_(k) be the "
                f"k = {values['k']} order statistic in ascending order. Using "
                "F_k(t) = P(X_(k) <= t) = sum_{j=k}^{n} C(n,j) "
                "(t/N)^j (1-t/N)^(n-j), compute F_k(m) for m = "
                f"{values['m']}, the expectation E[X_(k)] = sum_{{t=1}}^{{N}} "
                "t*(F_k(t)-F_k(t-1)), and the probability mass "
                f"P(X_(k) = {values['x']}) = F_k(x)-F_k(x-1). Return a JSON "
                "object with keys distribution_function_at_m, "
                "kth_expectation, and kth_probability_mass, all exact "
                "rationals."
            )
        return (
            "A contingency table has 2 rows and "
            f"{len(values['observed'][0])} columns with observed counts "
            f"{values['observed']}. Under the independence model, the expected "
            "count in row i and column j is row_total_i * column_total_j / N, "
            "where N is the grand total. Compute the row totals, column "
            "totals, the matrix of exact rational expected counts, the "
            "Pearson chi-square statistic sum (O-E)^2/E without any Yates "
            "correction, and the degrees of freedom df = k-1 for k columns. "
            "Return a JSON object with keys row_totals, column_totals, "
            "expected_counts, chi_square, and df."
        )


@register_generator
class DistributionContingencyWordProblemGenerator(DistributionContingencyGenerator):
    generator_id = "msc62_distribution_contingency_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        if values["mode"] == "order_statistics":
            return (
                "A quality-control experiment records "
                f"{values['n']} independent uniform draws from the integer "
                f"labels 1 through {values['N']}, with replacement. Order the "
                f"draws and select the order statistic X_(k) with k = {values['k']}. "
                "Find the exact probability that this order statistic "
                f"is at most {values['m']}, its exact expected value, and the "
                f"exact probability that it equals {values['x']}. Use "
                "F_k(t) = P(at least k draws are <= t) and "
                "P(X_(k)=x) = F_k(x)-F_k(x-1). Return JSON with keys "
                "distribution_function_at_m, kth_expectation, and "
                "kth_probability_mass as exact rationals."
            )
        return (
            "A survey cross-classifies two groups against "
            f"{len(values['observed'][0])} response categories. The observed "
            f"counts are {values['observed']}. Assuming row and column "
            "independence, compute each expected count as row total times "
            "column total divided by the grand total. Then compute the row "
            "totals, column totals, exact rational expected counts, Pearson's "
            "chi-square statistic without Yates correction, and df = k-1. "
            "Return JSON with keys row_totals, column_totals, "
            "expected_counts, chi_square, and df."
        )
