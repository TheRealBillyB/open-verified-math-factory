from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_PROJECTIVE_PRIMES = (2, 3, 5, 7, 11, 13)
_METRIC_SCALES_LOW = (Fraction(1),)
_METRIC_SCALES_MID = (Fraction(1), Fraction(1), Fraction(1, 2))
_METRIC_SCALES_HIGH = (
    Fraction(1),
    Fraction(1),
    Fraction(1, 2),
    Fraction(2),
    Fraction(3, 2),
)
_METRIC_SCALES_TOP = (
    Fraction(1),
    Fraction(1),
    Fraction(1, 2),
    Fraction(2),
    Fraction(3, 2),
    Fraction(2, 3),
)
_ELLIPTIC_H_LOW = (Fraction(1),)
_ELLIPTIC_H_MID = (Fraction(1), Fraction(2))
_ELLIPTIC_H_HIGH = (Fraction(1), Fraction(2), Fraction(1, 2))
_ELLIPTIC_H_TOP = (
    Fraction(1),
    Fraction(2),
    Fraction(3),
    Fraction(1, 2),
    Fraction(2, 3),
    Fraction(3, 2),
)

_PROJECTIVE_OUTPUT = (
    "Return a JSON object with exactly the keys point_p_canonical, "
    "point_q_canonical, line_through_pq, line_intersection, p_on_l1, q_on_l1, "
    "line_through_pq_contains_p, line_through_pq_contains_q, collinearity_holds, "
    "and plane_size. Canonical points and lines are triples of least nonnegative "
    "residues whose first nonzero entry is 1. A point [x:y:z] lies on the line "
    "[a:b:c] exactly when ax + by + cz = 0 modulo p. The incidence and "
    "collinearity entries are booleans, and plane_size is an integer."
)

_METRIC_OUTPUT = (
    "Return a JSON object with exactly the keys symmetry, zero_diagonal, "
    "nonnegative, triangle_inequality, metric_valid, diameter, eccentricities, "
    "radius, center_set, open_balls, and closed_balls. The first five entries are "
    "booleans. diameter, radius, and every eccentricity are canonical rational "
    "strings. center_set and the ball lists contain zero-based point indices in "
    "increasing order. The eccentricity of point i is max_j d(i,j), radius is "
    "the least eccentricity, and center_set contains every point attaining it. "
    "Ball answers follow the order of the supplied queries. metric_valid also "
    "requires any two distinct points to be a positive distance apart."
)

_ELLIPTIC_OUTPUT = (
    "Return a JSON object with exactly the keys solution, stencil_residuals, "
    "source_residuals, max_residual_zero, and dirichlet_holds. solution, "
    "stencil_residuals, and source_residuals are n by n arrays of canonical "
    "rational strings in row-major interior order. A stencil residual is "
    "L_h u at that cell and a source residual is L_h u - f. "
    "max_residual_zero records whether every source residual vanishes, and "
    "dirichlet_holds confirms that the outer grid stays equal to the supplied "
    "boundary data."
)


def _rational_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _value_text(value: int | str | Fraction) -> str:
    if isinstance(value, Fraction):
        return fraction_text(value)
    return str(value)


def _tuple_text(values: list[int] | list[str] | tuple[int, ...]) -> str:
    return "(" + ", ".join(str(value) for value in values) + ")"


def _matrix_text(matrix: list[list[int | str]]) -> str:
    return (
        "["
        + "; ".join("(" + ", ".join(_value_text(value) for value in row) + ")" for row in matrix)
        + "]"
    )


def _queries_text(queries: list[list[int | str]]) -> str:
    return (
        "["
        + ", ".join(f"(center {query[0]}, radius {_value_text(query[1])})" for query in queries)
        + "]"
    )


# ---------------------------------------------------------------------------
# 51A20 projective plane PG(2, F_p)


def _projective_prime(rng: random.Random, difficulty: int) -> int:
    if difficulty <= 2:
        allowed = (2, 3)
    elif difficulty <= 4:
        allowed = (2, 3, 5)
    elif difficulty <= 6:
        allowed = (2, 3, 5, 7)
    elif difficulty <= 8:
        allowed = (2, 3, 5, 7, 11)
    else:
        allowed = _PROJECTIVE_PRIMES
    return rng.choice(allowed)


def _canonical_projective_points(p: int) -> list[list[int]]:
    points = [[1, y, z] for y in range(p) for z in range(p)]
    points.extend([0, 1, z] for z in range(p))
    points.append([0, 0, 1])
    return points


def _raw_projective_vector(
    rng: random.Random,
    p: int,
    canonical: list[int],
    noise_bound: int,
) -> list[int]:
    scalar = rng.randint(1, p - 1)
    return [scalar * entry + p * rng.randint(-noise_bound, noise_bound) for entry in canonical]


def _canonical_mod(vector: list[int], p: int) -> list[int]:
    reduced = [entry % p for entry in vector]
    if not any(reduced):
        raise ValueError("the zero triple has no projective representative")
    first = next(entry for entry in reduced if entry)
    inverse = pow(first, p - 2, p)
    return [(entry * inverse) % p for entry in reduced]


def _cross_mod(left: list[int], right: list[int], p: int) -> list[int]:
    return [
        (left[1] * right[2] - left[2] * right[1]) % p,
        (left[2] * right[0] - left[0] * right[2]) % p,
        (left[0] * right[1] - left[1] * right[0]) % p,
    ]


def _incident(point: list[int], line: list[int], p: int) -> bool:
    return sum(point[index] * line[index] for index in range(3)) % p == 0


def _projective_solution(
    p: int,
    point_p: list[int],
    point_q: list[int],
    line_l1: list[int],
    line_l2: list[int],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    canonical_p = _canonical_mod(point_p, p)
    canonical_q = _canonical_mod(point_q, p)
    line_through = _canonical_mod(
        [
            point_p[1] * point_q[2] - point_p[2] * point_q[1],
            point_p[2] * point_q[0] - point_p[0] * point_q[2],
            point_p[0] * point_q[1] - point_p[1] * point_q[0],
        ],
        p,
    )
    line_intersection = _canonical_mod(
        [
            line_l1[1] * line_l2[2] - line_l1[2] * line_l2[1],
            line_l1[2] * line_l2[0] - line_l1[0] * line_l2[2],
            line_l1[0] * line_l2[1] - line_l1[1] * line_l2[0],
        ],
        p,
    )
    p_on_l1 = _incident(point_p, line_l1, p)
    q_on_l1 = _incident(point_q, line_l1, p)
    contains_p = _incident(point_p, line_through, p)
    contains_q = _incident(point_q, line_through, p)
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


def _projective_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    p = _projective_prime(rng, difficulty)
    noise_bound = difficulty // 3
    canonical_points = _canonical_projective_points(p)
    canonical_p = list(rng.choice(canonical_points))
    canonical_q = list(rng.choice(canonical_points))
    while canonical_q == canonical_p:
        canonical_q = list(rng.choice(canonical_points))
    canonical_l1 = list(rng.choice(canonical_points))
    canonical_l2 = list(rng.choice(canonical_points))
    while canonical_l2 == canonical_l1:
        canonical_l2 = list(rng.choice(canonical_points))

    point_p = _raw_projective_vector(rng, p, canonical_p, noise_bound)
    point_q = _raw_projective_vector(rng, p, canonical_q, noise_bound)
    line_l1 = _raw_projective_vector(rng, p, canonical_l1, noise_bound)
    line_l2 = _raw_projective_vector(rng, p, canonical_l2, noise_bound)
    if not any(_cross_mod(point_p, point_q, p)):
        raise ValueError("generated projective points must be distinct")
    if not any(_cross_mod(line_l1, line_l2, p)):
        raise ValueError("generated projective lines must be distinct")

    answer, steps = _projective_solution(p, point_p, point_q, line_l1, line_l2)
    spec = {
        "spec_version": 1,
        "task_type": "projective_plane",
        "inputs": {
            "p": p,
            "P": point_p,
            "Q": point_q,
            "l1": line_l1,
            "l2": line_l2,
        },
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "point_p_canonical",
                "point_q_canonical",
                "line_through_pq",
                "line_intersection",
                "p_on_l1",
                "q_on_l1",
                "line_through_pq_contains_p",
                "line_through_pq_contains_q",
                "collinearity_holds",
                "plane_size",
            ],
        },
    }
    structure_key = (
        f"projective_plane:p={p}:P={json_answer(point_p)}:Q={json_answer(point_q)}"
        f":l1={json_answer(line_l1)}:l2={json_answer(line_l2)}"
    )
    return spec, json_answer(answer), steps, structure_key


def _projective_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    p = values["p"]
    return (
        f"Work in the projective plane PG(2,F_{p}). Points and lines are nonzero "
        "homogeneous triples over the field, and two triples give the same object "
        "when one is a nonzero scalar multiple of the other. Use canonical "
        "homogeneous coordinates in which the first nonzero entry is 1. For "
        f"P = {_tuple_text(values['P'])}, Q = {_tuple_text(values['Q'])}, and "
        f"the lines l1 = {_tuple_text(values['l1'])}, "
        f"l2 = {_tuple_text(values['l2'])}, compute the canonical coordinates "
        "of both points, the cross-product line through P and Q, and the "
        "cross-product intersection of l1 and l2. Decide whether P and Q lie on "
        "l1, confirm that the constructed line contains both points, and give "
        f"the number of points of PG(2,F_{p}). {_PROJECTIVE_OUTPUT}"
    )


def _projective_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    p = values["p"]
    return (
        f"A finite geometry design works with sites and routes in PG(2,F_{p}). "
        "Each site or route is addressed by a nonzero homogeneous triple, with "
        "scalar multiples giving the same address. Two site addresses are "
        f"P = {_tuple_text(values['P'])} and Q = {_tuple_text(values['Q'])}; two "
        f"existing routes are l1 = {_tuple_text(values['l1'])} and "
        f"l2 = {_tuple_text(values['l2'])}. Normalize all addresses so the first "
        "nonzero coordinate is 1. Find the route joining the two sites by a "
        "cross product, find where the two existing routes meet, test whether "
        "either site lies on l1, verify that the joining route contains both "
        f"sites, and count the sites in the design. {_PROJECTIVE_OUTPUT}"
    )


# ---------------------------------------------------------------------------
# 54E35 finite metric spaces


def _metric_size(rng: random.Random, difficulty: int) -> int:
    if difficulty <= 2:
        return rng.choice((2, 3))
    if difficulty <= 4:
        return rng.choice((3, 4))
    if difficulty <= 6:
        return rng.choice((4, 5))
    if difficulty <= 8:
        return rng.choice((5, 6))
    return rng.choice((6, 7))


def _metric_scale(rng: random.Random, difficulty: int) -> Fraction:
    if difficulty <= 2:
        choices = _METRIC_SCALES_LOW
    elif difficulty <= 5:
        choices = _METRIC_SCALES_MID
    elif difficulty <= 8:
        choices = _METRIC_SCALES_HIGH
    else:
        choices = _METRIC_SCALES_TOP
    return rng.choice(choices)


def _l1_metric(rng: random.Random, n: int, difficulty: int) -> list[list[int]]:
    dimension = 1 if difficulty <= 2 else rng.choice((1, 2, 3))
    coordinate_bound = 2 + difficulty
    points: set[tuple[int, ...]] = set()
    while len(points) < n:
        points.add(
            tuple(rng.randint(-coordinate_bound, coordinate_bound) for _ in range(dimension))
        )
    ordered = sorted(points)
    return [
        [sum(abs(left[axis] - right[axis]) for axis in range(dimension)) for right in ordered]
        for left in ordered
    ]


def _shortest_path_metric(
    rng: random.Random,
    n: int,
    difficulty: int,
) -> list[list[int]]:
    weight_bound = 2 + difficulty
    distances = [[0] * n for _ in range(n)]
    for row in range(n):
        for column in range(row + 1, n):
            weight = rng.randint(1, weight_bound)
            distances[row][column] = weight
            distances[column][row] = weight
    for middle in range(n):
        for row in range(n):
            for column in range(n):
                candidate = distances[row][middle] + distances[middle][column]
                if candidate < distances[row][column]:
                    distances[row][column] = candidate
    return distances


def _metric_queries(
    rng: random.Random,
    n: int,
    difficulty: int,
    scale: Fraction,
    diameter: Fraction,
) -> list[list[int | str]]:
    count = rng.randint(1, 1 + difficulty // 3)
    max_units = int(diameter / scale)
    queries: list[list[int | str]] = []
    for _ in range(count):
        radius = scale * rng.randint(0, max_units + 2)
        queries.append([rng.randrange(n), _rational_input(radius)])
    return queries


def _metric_solution(
    matrix: list[list[Fraction]],
    open_queries: list[list[int | str]],
    closed_queries: list[list[int | str]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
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

    def balls(queries: list[list[int | str]], *, closed: bool) -> list[list[int]]:
        answer: list[list[int]] = []
        for query in queries:
            center = int(query[0])
            query_radius = Fraction(query[1])
            members = [
                index
                for index in range(size)
                if (
                    matrix[center][index] <= query_radius
                    if closed
                    else matrix[center][index] < query_radius
                )
            ]
            answer.append(members)
        return answer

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


def _metric_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    n = _metric_size(rng, difficulty)
    scale = _metric_scale(rng, difficulty)
    if rng.random() < 0.5:
        integer_matrix = _l1_metric(rng, n, difficulty)
    else:
        integer_matrix = _shortest_path_metric(rng, n, difficulty)
    matrix = [[scale * value for value in row] for row in integer_matrix]
    matrix_inputs = [[_rational_input(value) for value in row] for row in matrix]
    diameter = max(value for row in matrix for value in row)
    open_queries = _metric_queries(rng, n, difficulty, scale, diameter)
    closed_queries = _metric_queries(rng, n, difficulty, scale, diameter)
    answer, steps = _metric_solution(matrix, open_queries, closed_queries)
    spec = {
        "spec_version": 1,
        "task_type": "finite_metric_space",
        "inputs": {
            "distance_matrix": matrix_inputs,
            "open_ball_queries": open_queries,
            "closed_ball_queries": closed_queries,
        },
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "symmetry",
                "zero_diagonal",
                "nonnegative",
                "triangle_inequality",
                "metric_valid",
                "diameter",
                "eccentricities",
                "radius",
                "center_set",
                "open_balls",
                "closed_balls",
            ],
        },
    }
    structure_key = (
        "finite_metric_space:"
        f"d={json_answer(matrix_inputs)}"
        f":open={json_answer(open_queries)}"
        f":closed={json_answer(closed_queries)}"
    )
    return spec, json_answer(answer), steps, structure_key


def _metric_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        "Let d be the exact rational distance function on the finite index set "
        f"of labels 0 through {len(values['distance_matrix']) - 1}, with matrix "
        f"{_matrix_text(values['distance_matrix'])}. Check symmetry, the zero "
        "diagonal condition, nonnegativity, and the triangle inequality for every "
        "ordered triple. Report whether d is a metric, its diameter, all point "
        f"eccentricities, its radius and center, and the balls for the open "
        f"queries {_queries_text(values['open_ball_queries'])} and closed "
        f"queries {_queries_text(values['closed_ball_queries'])}. "
        f"{_METRIC_OUTPUT}"
    )


def _metric_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        f"A delivery cooperative records travel costs among {len(values['distance_matrix'])} "
        "depots. The exact cost table, with rows and columns indexed from zero, is "
        f"{_matrix_text(values['distance_matrix'])}. Audit the table as a possible "
        "finite metric: test the metric axioms, measure the farthest-pair cost, "
        "compute each depot's farthest-neighbor cost, and identify the most central "
        f"depots. Dispatch zones use open balls for "
        f"{_queries_text(values['open_ball_queries'])} and closed balls for "
        f"{_queries_text(values['closed_ball_queries'])}; list the depot indices in "
        f"each zone. {_METRIC_OUTPUT}"
    )


# ---------------------------------------------------------------------------
# 65N06 elliptic finite differences


def _elliptic_size(rng: random.Random, difficulty: int) -> int:
    if difficulty <= 4:
        return 2
    if difficulty <= 6:
        return rng.choice((2, 3))
    return 3


def _elliptic_h(rng: random.Random, difficulty: int) -> Fraction:
    if difficulty <= 2:
        choices = _ELLIPTIC_H_LOW
    elif difficulty <= 4:
        choices = _ELLIPTIC_H_MID
    elif difficulty <= 7:
        choices = _ELLIPTIC_H_HIGH
    else:
        choices = _ELLIPTIC_H_TOP
    return rng.choice(choices)


def _ensure_side_nonzero(
    grid: list[list[int]],
    cells: list[tuple[int, int]],
    bound: int,
    rng: random.Random,
) -> None:
    if all(grid[row][column] == 0 for row, column in cells):
        row, column = cells[rng.randrange(len(cells))]
        grid[row][column] = rng.choice((-1, 1)) * rng.randint(1, bound)


def _elliptic_system(
    n: int,
    h: Fraction,
    boundary: list[list[int]],
    source: list[list[int]],
) -> tuple[list[list[Fraction]], list[Fraction]]:
    size = n * n
    coefficients = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    rhs = [Fraction(0) for _ in range(size)]
    for row in range(1, n + 1):
        for column in range(1, n + 1):
            equation = (row - 1) * n + (column - 1)
            coefficients[equation][equation] = Fraction(-4)
            boundary_sum = Fraction(0)
            for row_step, column_step in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor_row = row + row_step
                neighbor_column = column + column_step
                if 1 <= neighbor_row <= n and 1 <= neighbor_column <= n:
                    neighbor = (neighbor_row - 1) * n + (neighbor_column - 1)
                    coefficients[equation][neighbor] += 1
                else:
                    boundary_sum += boundary[neighbor_row][neighbor_column]
            rhs[equation] = h * h * source[row - 1][column - 1] - boundary_sum
    return coefficients, rhs


def _solve_fraction_system(
    coefficients: list[list[Fraction]],
    rhs: list[Fraction],
) -> list[Fraction]:
    size = len(rhs)
    augmented = [
        [coefficients[row][column] for column in range(size)] + [rhs[row]] for row in range(size)
    ]
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if augmented[row][column] != 0),
            None,
        )
        if pivot is None:
            raise ValueError("elliptic finite-difference system is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [entry / pivot_value for entry in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(
                        augmented[row],
                        augmented[column],
                        strict=True,
                    )
                ]
    return [augmented[row][size] for row in range(size)]


def _elliptic_solution(
    n: int,
    h: Fraction,
    boundary: list[list[int]],
    source: list[list[int]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    coefficients, rhs = _elliptic_system(n, h, boundary, source)
    unknowns = _solve_fraction_system(coefficients, rhs)
    solution = [[unknowns[row * n + column] for column in range(n)] for row in range(n)]
    stencils: list[list[Fraction]] = []
    residuals: list[list[Fraction]] = []
    for row in range(1, n + 1):
        stencil_row: list[Fraction] = []
        residual_row: list[Fraction] = []
        for column in range(1, n + 1):
            up = Fraction(boundary[row - 1][column]) if row == 1 else solution[row - 2][column - 1]
            down = Fraction(boundary[row + 1][column]) if row == n else solution[row][column - 1]
            left = (
                Fraction(boundary[row][column - 1])
                if column == 1
                else solution[row - 1][column - 2]
            )
            right = (
                Fraction(boundary[row][column + 1]) if column == n else solution[row - 1][column]
            )
            center = solution[row - 1][column - 1]
            stencil = (up + down + left + right - 4 * center) / (h * h)
            stencil_row.append(stencil)
            residual_row.append(stencil - source[row - 1][column - 1])
        stencils.append(stencil_row)
        residuals.append(residual_row)
    max_residual_zero = all(value == 0 for row in residuals for value in row)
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
    solution_text = [[fraction_text(value) for value in row] for row in solution]
    stencil_text = [[fraction_text(value) for value in row] for row in stencils]
    residual_text = [[fraction_text(value) for value in row] for row in residuals]
    answer = {
        "solution": solution_text,
        "stencil_residuals": stencil_text,
        "source_residuals": residual_text,
        "max_residual_zero": max_residual_zero,
        "dirichlet_holds": dirichlet_holds,
    }
    unknown_order = [[row, column] for row in range(n) for column in range(n)]
    coefficient_text = [[fraction_text(value) for value in row] for row in coefficients]
    steps = (
        step_text(
            "finite_difference_system",
            unknown_order=unknown_order,
            h=fraction_text(h),
            coefficient_matrix=coefficient_text,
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


def _elliptic_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    n = _elliptic_size(rng, difficulty)
    h = _elliptic_h(rng, difficulty)
    bound = 1 + difficulty
    boundary = [[0 for _ in range(n + 2)] for _ in range(n + 2)]
    for row in range(n + 2):
        for column in range(n + 2):
            if row in (0, n + 1) or column in (0, n + 1):
                boundary[row][column] = rng.randint(-bound, bound)
    _ensure_side_nonzero(boundary, [(0, column) for column in range(n + 2)], bound, rng)
    _ensure_side_nonzero(
        boundary,
        [(n + 1, column) for column in range(n + 2)],
        bound,
        rng,
    )
    _ensure_side_nonzero(boundary, [(row, 0) for row in range(n + 2)], bound, rng)
    _ensure_side_nonzero(
        boundary,
        [(row, n + 1) for row in range(n + 2)],
        bound,
        rng,
    )
    source = [[rng.randint(-bound, bound) for _ in range(n)] for _ in range(n)]
    if not any(value for row in source for value in row):
        source[rng.randrange(n)][rng.randrange(n)] = rng.choice((-1, 1)) * rng.randint(
            1,
            bound,
        )
    answer, steps = _elliptic_solution(n, h, boundary, source)
    spec = {
        "spec_version": 1,
        "task_type": "elliptic_finite_difference",
        "inputs": {
            "n": n,
            "h": _rational_input(h),
            "boundary_values": boundary,
            "source": source,
        },
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "solution",
                "stencil_residuals",
                "source_residuals",
                "max_residual_zero",
                "dirichlet_holds",
            ],
        },
    }
    structure_key = (
        "elliptic_finite_difference:"
        f"n={n}:h={json_answer(_rational_input(h))}"
        f":boundary={json_answer(boundary)}:source={json_answer(source)}"
    )
    return spec, json_answer(answer), steps, structure_key


def _elliptic_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    n = values["n"]
    return (
        f"Discretize the two-dimensional Poisson equation on a square grid with "
        f"interior size n = {n} and positive spacing h = {_value_text(values['h'])}. "
        f"The full (n+2) by (n+2) Dirichlet data array, including the fixed outer "
        f"ring, is {_matrix_text(values['boundary_values'])}. The source values at "
        f"the n by n interior cells are {_matrix_text(values['source'])}. Index the "
        "full array by rows and columns 0 through n+1, with unknown interior values "
        "u(i,j) for 1 <= i,j <= n. At each interior cell impose "
        "(u(i-1,j) + u(i+1,j) + u(i,j-1) + u(i,j+1) - 4u(i,j))/h^2 = f(i,j). "
        "Solve the resulting exact linear system, then evaluate the stencil and "
        f"the source residual at every interior cell. {_ELLIPTIC_OUTPUT}"
    )


def _article_for(value: int) -> str:
    return "an" if value in {8, 11, 18} or 80 <= value < 90 else "a"


def _elliptic_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    n = values["n"]
    return (
        f"A square plate is sampled on {_article_for(n + 2)} {n + 2} by {n + 2} "
        "lattice with spacing "
        f"h = {_value_text(values['h'])}. The outer ring is held at the fixed "
        f"temperatures {_matrix_text(values['boundary_values'])}, while the "
        f"interior heat sources at the {n} by {n} unknown cells are "
        f"{_matrix_text(values['source'])}. For each unknown cell, the steady-state "
        "five-point balance says that the sum of its four neighbors minus four "
        "times its own temperature, divided by h^2, equals the local source. "
        "Recover all interior temperatures exactly, recompute each five-point "
        "stencil, subtract the source to check the balance, and confirm that the "
        f"fixed outer ring was respected. {_ELLIPTIC_OUTPUT}"
    )


@register_generator
class ProjectivePlaneGenerator(L3SpecGenerator):
    generator_id = "msc51_projective_plane_v1"
    verifier_id = "msc51_projective_plane_verifier_v1"
    msc_codes = ("51A20",)
    msc_primary = "51"
    branch_name = "projective_plane"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc51_projective_plane_family"
    seed_scope = "msc51_projective_plane_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _projective_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _projective_symbolic(spec)


@register_generator
class ProjectivePlaneWordProblemGenerator(ProjectivePlaneGenerator):
    generator_id = "msc51_projective_plane_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _projective_word(spec)


@register_generator
class FiniteMetricGenerator(L3SpecGenerator):
    generator_id = "msc54_finite_metric_v1"
    verifier_id = "msc54_finite_metric_verifier_v1"
    msc_codes = ("54E35",)
    msc_primary = "54"
    branch_name = "finite_metric_space"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc54_finite_metric_family"
    seed_scope = "msc54_finite_metric_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _metric_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _metric_symbolic(spec)


@register_generator
class FiniteMetricWordProblemGenerator(FiniteMetricGenerator):
    generator_id = "msc54_finite_metric_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _metric_word(spec)


@register_generator
class EllipticFiniteDifferenceGenerator(L3SpecGenerator):
    generator_id = "msc65_elliptic_fd_v1"
    verifier_id = "msc65_elliptic_fd_verifier_v1"
    msc_codes = ("65N06",)
    msc_primary = "65"
    branch_name = "elliptic_finite_difference"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc65_elliptic_fd_family"
    seed_scope = "msc65_elliptic_fd_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _elliptic_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _elliptic_symbolic(spec)


@register_generator
class EllipticFiniteDifferenceWordProblemGenerator(EllipticFiniteDifferenceGenerator):
    generator_id = "msc65_elliptic_fd_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _elliptic_word(spec)


__all__ = [
    "EllipticFiniteDifferenceGenerator",
    "EllipticFiniteDifferenceWordProblemGenerator",
    "FiniteMetricGenerator",
    "FiniteMetricWordProblemGenerator",
    "ProjectivePlaneGenerator",
    "ProjectivePlaneWordProblemGenerator",
]
