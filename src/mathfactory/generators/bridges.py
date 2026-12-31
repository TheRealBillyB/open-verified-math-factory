from __future__ import annotations

import json
import random
from fractions import Fraction
from math import gcd
from typing import Any

import sympy as sp

from ..dedup import canonical_sympy_structure
from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _matrix_expression_entries(matrix: sp.Matrix) -> list[list[str]]:
    return [
        [sp.sstr(sp.cancel(matrix[row, column])) for column in range(matrix.cols)]
        for row in range(matrix.rows)
    ]


def _linear_ode_steps(
    matrix: sp.Matrix,
    initial: sp.Matrix,
) -> tuple[str, ...]:
    t = sp.Symbol("t")
    exponential = (matrix * t).exp()
    solution = exponential * initial
    matrix_values = [[int(matrix[row, column]) for column in range(2)] for row in range(2)]
    initial_values = [int(value) for value in initial]
    return (
        step_text(
            "matrix_exponential",
            A=matrix_values,
            variable="t",
            value=_matrix_expression_entries(exponential),
        ),
        step_text(
            "closed_form_solution",
            initial=initial_values,
            value=_matrix_expression_entries(solution),
        ),
    )


@register_generator
class LinearOdeSystemGenerator:
    generator_id = "msc15_34_linear_ode_system_v1"
    verifier_id = "msc15_34_linear_ode_system_verifier_v1"
    msc_codes = ("15A18", "34A30")
    msc_primary = "34"
    branch_name = "linear_algebra_ode_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc15_34_linear_ode_system_family"
    seed_scope = "msc15_34_linear_ode_system_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 1 + difficulty // 2
        x0 = [rng.randint(-bound, bound), rng.randint(-bound, bound)]
        t = sp.Symbol("t")
        if difficulty <= 7:
            shear = rng.randint(-2, 2)
            if rng.getrandbits(1):
                basis = sp.Matrix([[1, shear], [0, 1]])
            else:
                basis = sp.Matrix([[1, 0], [shear, 1]])
            first_eigenvalue = rng.choice([value for value in range(-3, 4) if value != 0])
            second_eigenvalue = rng.choice(
                [value for value in range(-3, 4) if value not in {0, first_eigenvalue}]
            )
            inverse_basis = basis.inv()
            matrix = basis * sp.diag(first_eigenvalue, second_eigenvalue) * inverse_basis
            coefficients = inverse_basis * sp.Matrix(x0)
            solution = basis * sp.Matrix(
                [
                    coefficients[0] * sp.exp(first_eigenvalue * t),
                    coefficients[1] * sp.exp(second_eigenvalue * t),
                ]
            )
        else:
            a = rng.randint(-bound, bound)
            b = rng.randint(-bound, bound)
            d = rng.randint(-bound, bound)
            matrix = sp.Matrix([[a, b], [b, d]])
            solution = (matrix * t).exp() * sp.Matrix(x0)
        spec = {
            "spec_version": 1,
            "task_type": "linear_ode_system",
            "domain": {"independent_variable": "t", "dimension": 2},
            "inputs": {
                "A": [[int(matrix[row, column]) for column in range(2)] for row in range(2)],
                "x0": x0,
            },
            "answer_schema": {
                "kind": "matrix_expr",
                "rows": 2,
                "columns": 1,
                "variable": "t",
            },
        }
        answer = json.dumps(
            [[sp.sstr(sp.cancel(value))] for value in solution],
            separators=(",", ":"),
        )
        structure_key = f"la_ode_system:A={canonical_sympy_structure(matrix)}:x0={tuple(x0)}"
        return spec, answer, _linear_ode_steps(matrix, sp.Matrix(x0)), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["A"]
        x0 = spec["inputs"]["x0"]
        return (
            f"Solve x'(t) = A x(t), A = {matrix}, with x(0) = {x0}. "
            "Return a JSON column vector of closed-form expressions in t."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class LinearOdeSystemWordProblemGenerator(LinearOdeSystemGenerator):
    generator_id = "msc15_34_linear_ode_system_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        matrix = spec["inputs"]["A"]
        x0 = spec["inputs"]["x0"]
        return (
            "Two coupled populations evolve according to x'(t) = A x(t), "
            f"with interaction matrix A = {matrix} and initial populations x(0) = {x0}. "
            "Find both population functions as a JSON column vector."
        )


@register_generator
class RandomWalkStationaryGenerator:
    generator_id = "msc05_60_random_walk_stationary_v1"
    verifier_id = "msc05_60_random_walk_stationary_verifier_v1"
    msc_codes = ("05C50", "60J10")
    msc_primary = "60"
    branch_name = "graph_probability_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc05_60_random_walk_stationary_family"
    seed_scope = "msc05_60_random_walk_stationary_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = min(3 + difficulty // 3, 6)
        edges = set()
        for vertex in range(1, n):
            parent = rng.randrange(vertex)
            edges.add(tuple(sorted((vertex, parent))))
        for u in range(n):
            for v in range(u + 1, n):
                if (u, v) not in edges and rng.random() < 0.25:
                    edges.add((u, v))
        edge_list = sorted(edges)
        degree = [0] * n
        for u, v in edge_list:
            degree[u] += 1
            degree[v] += 1
        total_degree = sum(degree)
        stationary = [Fraction(value, total_degree) for value in degree]
        spec = {
            "spec_version": 1,
            "task_type": "random_walk_stationary",
            "inputs": {"vertices": n, "edges": [list(edge) for edge in edge_list]},
            "answer_schema": {
                "kind": "json_list",
                "length": n,
                "elements": "exact_rational",
            },
        }
        answer = json.dumps([str(value) for value in stationary], separators=(",", ":"))
        structure_key = f"random_walk_stationary:n={n}:edges={tuple(edge_list)}"
        steps = (
            step_text("degrees", degrees=degree, total_degree=total_degree),
            step_text(
                "stationary_distribution",
                distribution=[str(value) for value in stationary],
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        edges = spec["inputs"]["edges"]
        n = int(spec["inputs"]["vertices"])
        return (
            f"Consider a random walk on vertices 0..{n - 1} with edges {edges}. "
            "At each step the walker moves uniformly to an adjacent vertex. "
            "Return the stationary distribution as a JSON list ordered "
            "[P(0), P(1), ..., P(n-1)] of exact rationals."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class RandomWalkStationaryWordProblemGenerator(RandomWalkStationaryGenerator):
    generator_id = "msc05_60_random_walk_stationary_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        edges = spec["inputs"]["edges"]
        n = int(spec["inputs"]["vertices"])
        return (
            "A token moves between connected hubs numbered "
            f"0..{n - 1}. At each step it chooses one available connection "
            f"uniformly at random. The connections are {edges}. Find the "
            "long-run fraction of time spent at each hub as a JSON list ordered "
            "[P(0), P(1), ..., P(n-1)]."
        )


def _format_shift(variable: str, value: int) -> str:
    if value < 0:
        return f"{variable} + {abs(value)}"
    return f"{variable} - {value}"


def _format_linear(c: int, d: int) -> str:
    operator = "+" if d >= 0 else "-"
    return f"{c}*x {operator} {abs(d)}*y"


def quadratic_constraint_structure_key(
    a: int,
    b: int,
    c: int,
    d: int,
    e: int,
) -> str:
    divisor = gcd(gcd(abs(c), abs(d)), abs(e))
    if divisor > 1:
        c //= divisor
        d //= divisor
        e //= divisor
    return f"quadratic_constraint:a={a}:b={b}:c={c}:d={d}:e={e}"


@register_generator
class QuadraticConstraintGenerator:
    generator_id = "msc26_90_quadratic_constraint_v1"
    verifier_id = "msc26_90_quadratic_constraint_verifier_v1"
    msc_codes = ("26B10", "90C20")
    msc_primary = "90"
    branch_name = "calculus_optimization_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc26_90_quadratic_constraint_family"
    seed_scope = "msc26_90_quadratic_constraint_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 1 + difficulty
        a = rng.randint(-bound, bound)
        b = rng.randint(-bound, bound)
        c = rng.choice([value for value in range(-bound, bound + 1) if value != 0])
        d = rng.choice([value for value in range(-bound, bound + 1) if value != 0])
        e = rng.randint(-bound, bound)
        denominator = c * c + d * d
        multiplier = Fraction(2 * (c * a + d * b - e), denominator)
        x = a - multiplier * c / 2
        y = b - multiplier * d / 2
        objective = (x - a) ** 2 + (y - b) ** 2
        spec = {
            "spec_version": 1,
            "task_type": "quadratic_equality_optimization",
            "convention": "L = f + lambda*(c*x + d*y - e)",
            "inputs": {"a": a, "b": b, "c": c, "d": d, "e": e},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["x", "y", "lambda", "objective"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {
                "x": str(x),
                "y": str(y),
                "lambda": str(multiplier),
                "objective": str(objective),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = quadratic_constraint_structure_key(a, b, c, d, e)
        steps = (
            step_text(
                "constraint_feasibility",
                point=[str(x), str(y)],
                constraint_residual=str(c * x + d * y - e),
                feasible=True,
            ),
            step_text(
                "lagrange_stationarity",
                lambda_value=str(multiplier),
                stationarity_residuals=[
                    str(2 * (x - a) + multiplier * c),
                    str(2 * (y - b) + multiplier * d),
                ],
            ),
            step_text(
                "objective_value",
                objective=str(objective),
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        x_shift = _format_shift("x", int(values["a"]))
        y_shift = _format_shift("y", int(values["b"]))
        constraint = _format_linear(int(values["c"]), int(values["d"]))
        return (
            f"Minimize ({x_shift})^2 + ({y_shift})^2 subject to "
            f"{constraint} = {values['e']}. Use the Lagrangian convention "
            "L = f + lambda*(c*x + d*y - e). Return JSON with x, y, "
            "the Lagrange multiplier lambda, and the minimum objective value."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class QuadraticConstraintWordProblemGenerator(QuadraticConstraintGenerator):
    generator_id = "msc26_90_quadratic_constraint_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        constraint = _format_linear(int(values["c"]), int(values["d"]))
        return (
            "Find the point on the line "
            f"{constraint} = {values['e']} "
            f"closest to ({values['a']}, {values['b']}). Use "
            "L = f + lambda*(c*x + d*y - e). Return a JSON object with keys x, y, "
            "lambda, and objective, where (x, y) is the closest point, lambda is "
            "the Lagrange multiplier, and objective is the squared distance; all "
            "four values are exact rationals."
        )
