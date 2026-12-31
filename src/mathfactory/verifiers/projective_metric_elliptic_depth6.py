from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text

_MAX_PROJECTIVE_PRIME = 31
_MAX_PROJECTIVE_COORDINATE = 4096
_MAX_METRIC_POINTS = 10
_MAX_METRIC_QUERIES = 12
_MAX_METRIC_NUMERATOR = 1_000_000
_MAX_METRIC_DENOMINATOR = 10_000
_MAX_ELLIPTIC_PARAMETER_NUMERATOR = 4096
_MAX_ELLIPTIC_PARAMETER_DENOMINATOR = 1024
_MAX_ELLIPTIC_VALUE_NUMERATOR = 1_000_000
_MAX_ELLIPTIC_VALUE_DENOMINATOR = 10_000

_EXACT_RATIONAL = re.compile(r"[+-]?\d+(?:/[+-]?\d+)?")


def _require_spec(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    spec_version = spec.get("spec_version")
    if isinstance(spec_version, bool) or spec_version != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


def _integer(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum},{maximum}]")
    return value


def _fraction(
    value: object,
    *,
    label: str,
    numerator_bound: int,
    denominator_bound: int,
) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError(f"{label} must not be boolean")
    if isinstance(value, int):
        parsed = Fraction(value)
    elif isinstance(value, str):
        text = value.strip()
        if len(text) > 64 or not _EXACT_RATIONAL.fullmatch(text):
            raise CandidateParseError(f"{label} must be an exact rational")
        try:
            parsed = Fraction(text)
        except (ValueError, ZeroDivisionError) as exc:
            raise CandidateParseError(f"{label} must be an exact rational") from exc
    else:
        raise CandidateParseError(f"{label} must be an exact rational")
    if abs(parsed.numerator) > numerator_bound:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= parsed.denominator <= denominator_bound:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    return parsed


def _text(value: Fraction) -> str:
    return fraction_text(value)


def _matrix_text(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[_text(value) for value in row] for row in matrix]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 1
    return True


# ---------------------------------------------------------------------------
# 51A20 projective plane PG(2, F_p)


def _projective_triple(value: object, *, label: str) -> list[int]:
    if not isinstance(value, list) or len(value) != 3:
        raise CandidateParseError(f"{label} must be a homogeneous triple")
    return [
        _integer(
            entry,
            label=f"{label}[{index}]",
            minimum=-_MAX_PROJECTIVE_COORDINATE,
            maximum=_MAX_PROJECTIVE_COORDINATE,
        )
        for index, entry in enumerate(value)
    ]


def _projective_cross_mod(
    left: Sequence[int],
    right: Sequence[int],
    p: int,
) -> list[int]:
    return [
        (left[1] * right[2] - left[2] * right[1]) % p,
        (left[2] * right[0] - left[0] * right[2]) % p,
        (left[0] * right[1] - left[1] * right[0]) % p,
    ]


def _projective_canonical(vector: Sequence[int], p: int) -> list[int]:
    reduced = [entry % p for entry in vector]
    if not any(reduced):
        raise CandidateParseError("the zero triple is not a projective object")
    first = next(entry for entry in reduced if entry)
    inverse = pow(first, p - 2, p)
    return [(entry * inverse) % p for entry in reduced]


def _projective_incident(
    point: Sequence[int],
    line: Sequence[int],
    p: int,
) -> bool:
    return sum(point[index] * line[index] for index in range(3)) % p == 0


def _projective_inputs(
    spec: Mapping[str, Any],
) -> tuple[int, list[int], list[int], list[int], list[int]]:
    inputs = _require_spec(spec, "projective_plane")
    p = _integer(
        inputs.get("p"),
        label="p",
        minimum=2,
        maximum=_MAX_PROJECTIVE_PRIME,
    )
    if not _is_prime(p):
        raise CandidateParseError("p must be prime")
    point_p = _projective_triple(inputs.get("P"), label="P")
    point_q = _projective_triple(inputs.get("Q"), label="Q")
    line_l1 = _projective_triple(inputs.get("l1"), label="l1")
    line_l2 = _projective_triple(inputs.get("l2"), label="l2")
    for label, triple in (
        ("P", point_p),
        ("Q", point_q),
        ("l1", line_l1),
        ("l2", line_l2),
    ):
        if not any(entry % p for entry in triple):
            raise CandidateParseError(f"{label} must be nonzero modulo p")
    if not any(_projective_cross_mod(point_p, point_q, p)):
        raise CandidateParseError("P and Q must be distinct projective points")
    if not any(_projective_cross_mod(line_l1, line_l2, p)):
        raise CandidateParseError("l1 and l2 must be distinct projective lines")
    return p, point_p, point_q, line_l1, line_l2


def _derive_projective(
    spec: Mapping[str, Any],
) -> tuple[object, tuple[str, ...]]:
    p, point_p, point_q, line_l1, line_l2 = _projective_inputs(spec)
    canonical_p = _projective_canonical(point_p, p)
    canonical_q = _projective_canonical(point_q, p)
    line_through = _projective_canonical(
        _projective_cross_mod(point_p, point_q, p),
        p,
    )
    line_intersection = _projective_canonical(
        _projective_cross_mod(line_l1, line_l2, p),
        p,
    )
    p_on_l1 = _projective_incident(point_p, line_l1, p)
    q_on_l1 = _projective_incident(point_q, line_l1, p)
    contains_p = _projective_incident(point_p, line_through, p)
    contains_q = _projective_incident(point_q, line_through, p)
    collinear = contains_p and contains_q
    plane_size = p * p + p + 1
    answer = {
        "point_p_canonical": canonical_p,
        "point_q_canonical": canonical_q,
        "line_through_pq": line_through,
        "line_intersection": line_intersection,
        "p_on_l1": p_on_l1,
        "q_on_l1": q_on_l1,
        "line_through_pq_contains_p": contains_p,
        "line_through_pq_contains_q": contains_q,
        "collinearity_holds": collinear,
        "plane_size": plane_size,
    }
    steps = (
        step_text(
            "normalize_points",
            point_p_canonical=canonical_p,
            point_q_canonical=canonical_q,
        ),
        step_text(
            "cross_product_line",
            line_through_pq=line_through,
            line_through_pq_contains_p=contains_p,
            line_through_pq_contains_q=contains_q,
            collinearity_holds=collinear,
        ),
        step_text(
            "cross_product_intersection",
            line_intersection=line_intersection,
            p_on_l1=p_on_l1,
            q_on_l1=q_on_l1,
        ),
        step_text("incidence_plane_size", plane_size=plane_size),
    )
    return answer, steps


@register_verifier
class ProjectivePlaneVerifier(L3SpecVerifierBase):
    verifier_id = "msc51_projective_plane_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        return _derive_projective(spec)


# ---------------------------------------------------------------------------
# 54E35 finite metric spaces


def _metric_queries(
    value: object,
    *,
    label: str,
    size: int,
) -> list[tuple[int, Fraction]]:
    if not isinstance(value, list) or len(value) > _MAX_METRIC_QUERIES:
        raise CandidateParseError(f"{label} must be a bounded query list")
    queries: list[tuple[int, Fraction]] = []
    for index, raw_query in enumerate(value):
        if not isinstance(raw_query, list) or len(raw_query) != 2:
            raise CandidateParseError(f"{label}[{index}] must be [center, radius]")
        center = _integer(
            raw_query[0],
            label=f"{label}[{index}] center",
            minimum=0,
            maximum=size - 1,
        )
        radius = _fraction(
            raw_query[1],
            label=f"{label}[{index}] radius",
            numerator_bound=_MAX_METRIC_NUMERATOR,
            denominator_bound=_MAX_METRIC_DENOMINATOR,
        )
        queries.append((center, radius))
    return queries


def _metric_inputs(
    spec: Mapping[str, Any],
) -> tuple[
    list[list[Fraction]],
    list[tuple[int, Fraction]],
    list[tuple[int, Fraction]],
]:
    inputs = _require_spec(spec, "finite_metric_space")
    raw_matrix = inputs.get("distance_matrix")
    if not isinstance(raw_matrix, list) or not 1 <= len(raw_matrix) <= _MAX_METRIC_POINTS:
        raise CandidateParseError("distance_matrix must be a nonempty bounded square matrix")
    size = len(raw_matrix)
    matrix: list[list[Fraction]] = []
    for row_index, raw_row in enumerate(raw_matrix):
        if not isinstance(raw_row, list) or len(raw_row) != size:
            raise CandidateParseError("distance_matrix must be square")
        matrix.append(
            [
                _fraction(
                    value,
                    label=f"distance_matrix[{row_index}][{column_index}]",
                    numerator_bound=_MAX_METRIC_NUMERATOR,
                    denominator_bound=_MAX_METRIC_DENOMINATOR,
                )
                for column_index, value in enumerate(raw_row)
            ]
        )
    open_queries = _metric_queries(
        inputs.get("open_ball_queries"),
        label="open_ball_queries",
        size=size,
    )
    closed_queries = _metric_queries(
        inputs.get("closed_ball_queries"),
        label="closed_ball_queries",
        size=size,
    )
    return matrix, open_queries, closed_queries


def _derive_metric(
    spec: Mapping[str, Any],
) -> tuple[object, tuple[str, ...]]:
    matrix, open_queries, closed_queries = _metric_inputs(spec)
    size = len(matrix)
    symmetry = all(
        matrix[row][column] == matrix[column][row] for row in range(size) for column in range(size)
    )
    zero_diagonal = all(matrix[index][index] == 0 for index in range(size))
    nonnegative = all(value >= 0 for row in matrix for value in row)
    separated = all(
        matrix[row][column] != 0 for row in range(size) for column in range(size) if row != column
    )
    triangle_inequality = all(
        matrix[row][column] <= matrix[row][middle] + matrix[middle][column]
        for row in range(size)
        for column in range(size)
        for middle in range(size)
    )
    metric_valid = symmetry and zero_diagonal and nonnegative and separated and triangle_inequality
    diameter = max((value for row in matrix for value in row), default=Fraction(0))
    eccentricities = [
        max((matrix[row][column] for column in range(size)), default=Fraction(0))
        for row in range(size)
    ]
    radius = min(eccentricities, default=Fraction(0))
    center_set = [index for index, value in enumerate(eccentricities) if value == radius]

    def balls(queries: list[tuple[int, Fraction]], *, closed: bool) -> list[list[int]]:
        result: list[list[int]] = []
        for center, query_radius in queries:
            result.append(
                [
                    index
                    for index in range(size)
                    if (
                        matrix[center][index] <= query_radius
                        if closed
                        else matrix[center][index] < query_radius
                    )
                ]
            )
        return result

    open_balls = balls(open_queries, closed=False)
    closed_balls = balls(closed_queries, closed=True)
    answer = {
        "symmetry": symmetry,
        "zero_diagonal": zero_diagonal,
        "nonnegative": nonnegative,
        "triangle_inequality": triangle_inequality,
        "metric_valid": metric_valid,
        "diameter": fraction_text(diameter),
        "eccentricities": [fraction_text(value) for value in eccentricities],
        "radius": fraction_text(radius),
        "center_set": center_set,
        "open_balls": open_balls,
        "closed_balls": closed_balls,
    }
    steps = (
        step_text(
            "metric_axioms",
            symmetry=symmetry,
            zero_diagonal=zero_diagonal,
            nonnegative=nonnegative,
            triangle_inequality=triangle_inequality,
            metric_valid=metric_valid,
            diameter=fraction_text(diameter),
        ),
        step_text(
            "eccentricities_radius_center",
            eccentricities=[fraction_text(value) for value in eccentricities],
            radius=fraction_text(radius),
            center_set=center_set,
        ),
        step_text(
            "ball_membership",
            open_balls=open_balls,
            closed_balls=closed_balls,
        ),
    )
    return answer, steps


@register_verifier
class FiniteMetricVerifier(L3SpecVerifierBase):
    verifier_id = "msc54_finite_metric_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        return _derive_metric(spec)


# ---------------------------------------------------------------------------
# 65N06 elliptic finite differences


def _elliptic_grid(
    value: object,
    *,
    rows: int,
    columns: int,
    label: str,
) -> list[list[Fraction]]:
    if not isinstance(value, list) or len(value) != rows:
        raise CandidateParseError(f"{label} has the wrong row count")
    grid: list[list[Fraction]] = []
    for row_index, raw_row in enumerate(value):
        if not isinstance(raw_row, list) or len(raw_row) != columns:
            raise CandidateParseError(f"{label}[{row_index}] has the wrong length")
        grid.append(
            [
                _fraction(
                    entry,
                    label=f"{label}[{row_index}][{column_index}]",
                    numerator_bound=_MAX_ELLIPTIC_VALUE_NUMERATOR,
                    denominator_bound=_MAX_ELLIPTIC_VALUE_DENOMINATOR,
                )
                for column_index, entry in enumerate(raw_row)
            ]
        )
    return grid


def _elliptic_inputs(
    spec: Mapping[str, Any],
) -> tuple[int, Fraction, list[list[Fraction]], list[list[Fraction]]]:
    inputs = _require_spec(spec, "elliptic_finite_difference")
    n = _integer(inputs.get("n"), label="n", minimum=2, maximum=3)
    h = _fraction(
        inputs.get("h"),
        label="h",
        numerator_bound=_MAX_ELLIPTIC_PARAMETER_NUMERATOR,
        denominator_bound=_MAX_ELLIPTIC_PARAMETER_DENOMINATOR,
    )
    if h <= 0:
        raise CandidateParseError("h must be positive")
    boundary = _elliptic_grid(
        inputs.get("boundary_values"),
        rows=n + 2,
        columns=n + 2,
        label="boundary_values",
    )
    source = _elliptic_grid(
        inputs.get("source"),
        rows=n,
        columns=n,
        label="source",
    )
    return n, h, boundary, source


def _assemble_elliptic_system(
    n: int,
    h: Fraction,
    boundary: list[list[Fraction]],
    source: list[list[Fraction]],
) -> tuple[list[list[Fraction]], list[Fraction]]:
    unknown_count = n * n
    coefficients = [[Fraction(0) for _ in range(unknown_count)] for _ in range(unknown_count)]
    rhs = [Fraction(0) for _ in range(unknown_count)]
    for row in range(1, n + 1):
        for column in range(1, n + 1):
            equation = (row - 1) * n + (column - 1)
            coefficients[equation][equation] = Fraction(-4)
            boundary_total = Fraction(0)
            for row_delta, column_delta in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                next_row = row + row_delta
                next_column = column + column_delta
                if 1 <= next_row <= n and 1 <= next_column <= n:
                    neighbor = (next_row - 1) * n + (next_column - 1)
                    coefficients[equation][neighbor] += 1
                else:
                    boundary_total += boundary[next_row][next_column]
            rhs[equation] = h * h * source[row - 1][column - 1] - boundary_total
    return coefficients, rhs


def _solve_elliptic_system(
    coefficients: list[list[Fraction]],
    rhs: list[Fraction],
) -> list[Fraction]:
    size = len(rhs)
    work = [list(coefficients[row]) + [rhs[row]] for row in range(size)]
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if work[row][column] != 0),
            None,
        )
        if pivot is None:
            raise CandidateParseError("elliptic system does not have a unique solution")
        work[column], work[pivot] = work[pivot], work[column]
        pivot_value = work[column][column]
        work[column] = [entry / pivot_value for entry in work[column]]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column]
            if factor:
                work[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(work[row], work[column], strict=True)
                ]
    return [work[row][size] for row in range(size)]


def _derive_elliptic(
    spec: Mapping[str, Any],
) -> tuple[object, tuple[str, ...]]:
    n, h, boundary, source = _elliptic_inputs(spec)
    coefficients, rhs = _assemble_elliptic_system(n, h, boundary, source)
    unknowns = _solve_elliptic_system(coefficients, rhs)
    solution = [[unknowns[row * n + column] for column in range(n)] for row in range(n)]
    stencils: list[list[Fraction]] = []
    source_residuals: list[list[Fraction]] = []
    for row in range(1, n + 1):
        stencil_row: list[Fraction] = []
        residual_row: list[Fraction] = []
        for column in range(1, n + 1):
            up = boundary[row - 1][column] if row == 1 else solution[row - 2][column - 1]
            down = boundary[row + 1][column] if row == n else solution[row][column - 1]
            left = boundary[row][column - 1] if column == 1 else solution[row - 1][column - 2]
            right = boundary[row][column + 1] if column == n else solution[row - 1][column]
            center = solution[row - 1][column - 1]
            stencil = (up + down + left + right - 4 * center) / (h * h)
            stencil_row.append(stencil)
            residual_row.append(stencil - source[row - 1][column - 1])
        stencils.append(stencil_row)
        source_residuals.append(residual_row)
    max_residual_zero = all(value == 0 for row in source_residuals for value in row)
    full_grid = [list(row) for row in boundary]
    for row in range(n):
        for column in range(n):
            full_grid[row + 1][column + 1] = solution[row][column]
    dirichlet_holds = all(
        full_grid[row][column] == boundary[row][column]
        for row in range(n + 2)
        for column in range(n + 2)
        if row in (0, n + 1) or column in (0, n + 1)
    )
    if not max_residual_zero:
        raise CandidateParseError("elliptic solution has a nonzero source residual")
    if not dirichlet_holds:
        raise CandidateParseError("elliptic solution does not respect the boundary")
    solution_text = _matrix_text(solution)
    stencil_text = _matrix_text(stencils)
    residual_text = _matrix_text(source_residuals)
    answer = {
        "solution": solution_text,
        "stencil_residuals": stencil_text,
        "source_residuals": residual_text,
        "max_residual_zero": max_residual_zero,
        "dirichlet_holds": dirichlet_holds,
    }
    unknown_order = [[row, column] for row in range(n) for column in range(n)]
    steps = (
        step_text(
            "finite_difference_system",
            unknown_order=unknown_order,
            h=fraction_text(h),
            coefficient_matrix=_matrix_text(coefficients),
            rhs=[fraction_text(value) for value in rhs],
        ),
        step_text("solve_grid", solution=solution_text),
        step_text(
            "stencil_verification",
            stencil_residuals=stencil_text,
            source_residuals=residual_text,
            max_residual_zero=max_residual_zero,
            dirichlet_holds=dirichlet_holds,
        ),
    )
    return answer, steps


@register_verifier
class EllipticFiniteDifferenceVerifier(L3SpecVerifierBase):
    verifier_id = "msc65_elliptic_fd_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        return _derive_elliptic(spec)


__all__ = [
    "EllipticFiniteDifferenceVerifier",
    "FiniteMetricVerifier",
    "ProjectivePlaneVerifier",
]
