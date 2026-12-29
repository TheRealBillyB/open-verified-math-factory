from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


def _polynomial_value(coefficients: list[int], point: Fraction) -> Fraction:
    value = Fraction(0)
    for power, coefficient in enumerate(coefficients):
        value += coefficient * point**power
    return value


def _matrix_text(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[fraction_text(value) for value in row] for row in matrix]


def _vector_text(vector: list[Fraction]) -> list[str]:
    return [fraction_text(value) for value in vector]


def _identity_matrix(size: int) -> list[list[Fraction]]:
    return [[Fraction(1 if row == column else 0) for column in range(size)] for row in range(size)]


def _matmul(
    left: list[list[Fraction]],
    right: list[list[Fraction]],
) -> list[list[Fraction]]:
    size = len(left)
    return [
        [
            sum((left[row][inner] * right[inner][column] for inner in range(size)), Fraction(0))
            for column in range(size)
        ]
        for row in range(size)
    ]


def _charpoly(matrix: list[list[Fraction]]) -> list[Fraction]:
    """Return det(lambda*I - matrix) in descending coefficient order."""

    size = len(matrix)
    transform = _identity_matrix(size)
    coefficients = [Fraction(1)]
    for order in range(1, size + 1):
        product = _matmul(matrix, transform)
        coefficient = -sum((product[index][index] for index in range(size)), Fraction(0))
        coefficient /= order
        coefficients.append(coefficient)
        transform = [
            [product[row][column] + (coefficient if row == column else 0) for column in range(size)]
            for row in range(size)
        ]
    return coefficients


def _integer_coefficients(coefficients: list[Fraction]) -> list[int]:
    scale = 1
    for coefficient in coefficients:
        scale = math.lcm(scale, coefficient.denominator)
    integer_coefficients = [
        coefficient.numerator * (scale // coefficient.denominator) for coefficient in coefficients
    ]
    divisor = 0
    for coefficient in integer_coefficients:
        divisor = math.gcd(divisor, abs(coefficient))
    if divisor > 1:
        integer_coefficients = [coefficient // divisor for coefficient in integer_coefficients]
    if integer_coefficients[0] < 0:
        integer_coefficients = [-coefficient for coefficient in integer_coefficients]
    return integer_coefficients


def _positive_divisors(value: int) -> list[int]:
    divisors: set[int] = set()
    for candidate in range(1, math.isqrt(value) + 1):
        if value % candidate == 0:
            divisors.add(candidate)
            divisors.add(value // candidate)
    return sorted(divisors)


def _integer_polynomial_value(coefficients: list[int], point: Fraction) -> Fraction:
    value = Fraction(0)
    for coefficient in coefficients:
        value = value * point + coefficient
    return value


def _find_rational_root(coefficients: list[Fraction]) -> Fraction | None:
    if coefficients[-1] == 0:
        return Fraction(0)
    integer_coefficients = _integer_coefficients(coefficients)
    constant = abs(integer_coefficients[-1])
    leading = abs(integer_coefficients[0])
    for numerator in _positive_divisors(constant):
        for denominator in _positive_divisors(leading):
            for candidate in (
                Fraction(numerator, denominator),
                Fraction(-numerator, denominator),
            ):
                if _integer_polynomial_value(integer_coefficients, candidate) == 0:
                    return candidate
    return None


def _deflate(coefficients: list[Fraction], root: Fraction) -> list[Fraction]:
    quotient = [coefficients[0]]
    for coefficient in coefficients[1:]:
        quotient.append(coefficient + root * quotient[-1])
    remainder = quotient.pop()
    if remainder != 0:
        raise ArithmeticError("rational root did not divide the characteristic polynomial")
    return quotient


def _rational_characteristic_roots(coefficients: list[Fraction]) -> list[Fraction]:
    roots: list[Fraction] = []
    current = list(coefficients)
    while len(current) > 1:
        if len(current) == 2:
            roots.append(-current[1] / current[0])
            break
        root = _find_rational_root(current)
        if root is None:
            raise ArithmeticError("characteristic polynomial has a non-rational root")
        roots.append(root)
        current = _deflate(current, root)
    return roots


def _spectral_radius(matrix: list[list[Fraction]]) -> Fraction:
    roots = _rational_characteristic_roots(_charpoly(matrix))
    return max(abs(root) for root in roots)


def _frobenius_squared(matrix: list[list[Fraction]]) -> Fraction:
    return sum(
        (value * value for row in matrix for value in row),
        Fraction(0),
    )


def _gauss_seidel_matrix(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    size = len(matrix)
    lower = [
        [matrix[row][column] if row >= column else Fraction(0) for column in range(size)]
        for row in range(size)
    ]
    upper = [
        [-matrix[row][column] if row < column else Fraction(0) for column in range(size)]
        for row in range(size)
    ]
    inverse = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for row in range(size):
        diagonal = lower[row][row]
        if diagonal == 0:
            raise ArithmeticError("Gauss-Seidel diagonal is zero")
        inverse[row][row] = 1 / diagonal
        for column in range(row):
            inverse[row][column] = (
                -sum(
                    (lower[row][inner] * inverse[inner][column] for inner in range(column, row)),
                    Fraction(0),
                )
                / diagonal
            )
    return _matmul(inverse, upper)


def _jacobi_iterates(
    matrix: list[list[Fraction]],
    scaling: list[Fraction],
    rhs: list[int],
    initial: list[int],
    iterations: int,
) -> list[list[Fraction]]:
    size = len(matrix)
    current = [Fraction(value) for value in initial]
    iterates: list[list[Fraction]] = []
    for _ in range(iterations):
        updated = []
        for row in range(size):
            residual = Fraction(rhs[row]) - sum(
                (matrix[row][column] * current[column] for column in range(size)),
                Fraction(0),
            )
            updated.append(current[row] + residual / scaling[row])
        current = updated
        iterates.append(list(current))
    return iterates


def _gauss_seidel_iterates(
    matrix: list[list[Fraction]],
    rhs: list[int],
    initial: list[int],
    iterations: int,
) -> list[list[Fraction]]:
    size = len(matrix)
    current = [Fraction(value) for value in initial]
    iterates: list[list[Fraction]] = []
    for _ in range(iterations):
        updated = list(current)
        for row in range(size):
            lower_sum = sum(
                (matrix[row][column] * updated[column] for column in range(row)),
                Fraction(0),
            )
            upper_sum = sum(
                (matrix[row][column] * current[column] for column in range(row + 1, size)),
                Fraction(0),
            )
            updated[row] = (Fraction(rhs[row]) - lower_sum - upper_sum) / matrix[row][row]
        current = updated
        iterates.append(list(current))
    return iterates


def _iterative_answer(
    jacobi_iterates: list[list[Fraction]],
    gauss_seidel_iterates: list[list[Fraction]],
    jacobi_radius: Fraction,
    gauss_seidel_radius: Fraction,
    jacobi_frobenius: Fraction,
    gauss_seidel_frobenius: Fraction,
) -> dict[str, object]:
    return {
        "jacobi_iterates": [_vector_text(vector) for vector in jacobi_iterates],
        "gauss_seidel_iterates": [_vector_text(vector) for vector in gauss_seidel_iterates],
        "jacobi_spectral_radius": fraction_text(jacobi_radius),
        "gauss_seidel_spectral_radius": fraction_text(gauss_seidel_radius),
        "jacobi_frobenius_squared": fraction_text(jacobi_frobenius),
        "gauss_seidel_frobenius_squared": fraction_text(gauss_seidel_frobenius),
    }


def _iterative_steps(
    jacobi_matrix: list[list[Fraction]],
    gauss_seidel_matrix: list[list[Fraction]],
    jacobi_iterates: list[list[Fraction]],
    gauss_seidel_iterates: list[list[Fraction]],
    jacobi_radius: Fraction,
    gauss_seidel_radius: Fraction,
    jacobi_frobenius: Fraction,
    gauss_seidel_frobenius: Fraction,
) -> tuple[str, ...]:
    return (
        step_text("jacobi_matrix", value=_matrix_text(jacobi_matrix)),
        step_text("gauss_seidel_matrix", value=_matrix_text(gauss_seidel_matrix)),
        step_text(
            "iterates",
            jacobi=[_vector_text(vector) for vector in jacobi_iterates],
            gauss_seidel=[_vector_text(vector) for vector in gauss_seidel_iterates],
        ),
        step_text(
            "spectral_radii",
            jacobi=fraction_text(jacobi_radius),
            gauss_seidel=fraction_text(gauss_seidel_radius),
        ),
        step_text(
            "frobenius_squared",
            jacobi=fraction_text(jacobi_frobenius),
            gauss_seidel=fraction_text(gauss_seidel_frobenius),
        ),
    )


@register_generator
class QuadratureErrorGenerator(L3SpecGenerator):
    generator_id = "msc65_quadrature_error_v1"
    verifier_id = "msc65_quadrature_error_verifier_v1"
    msc_codes = ("65D30",)
    msc_primary = "65"
    branch_name = "numerical_analysis"
    framing_type = "symbolic"
    structure_family = "msc65_quadrature_error_family"
    seed_scope = "msc65_quadrature_error_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 1 + (difficulty - 1) * 7 // 9
        coefficient_bound = 2 + difficulty
        coefficients = [
            rng.randint(-coefficient_bound, coefficient_bound) for _ in range(degree + 1)
        ]
        while coefficients[-1] == 0:
            coefficients[-1] = rng.randint(-coefficient_bound, coefficient_bound)
        left = rng.randint(-coefficient_bound, coefficient_bound)
        width = rng.randint(1, coefficient_bound)
        right = left + width
        max_subintervals = min(10, 2 + 2 * ((difficulty - 1) // 2))
        subintervals = 2 * rng.randint(1, max_subintervals // 2)
        step = Fraction(right - left, subintervals)
        nodes = [left + index * step for index in range(subintervals + 1)]
        values = [_polynomial_value(coefficients, node) for node in nodes]
        trapezoid = step * ((values[0] + values[-1]) / 2 + sum(values[1:-1], Fraction(0)))
        simpson = (
            step
            * (
                values[0]
                + values[-1]
                + 4 * sum(values[1:-1:2], Fraction(0))
                + 2 * sum(values[2:-1:2], Fraction(0))
            )
            / 3
        )
        true_integral = sum(
            (
                Fraction(coefficient, power + 1)
                * (Fraction(right) ** (power + 1) - Fraction(left) ** (power + 1))
                for power, coefficient in enumerate(coefficients)
            ),
            Fraction(0),
        )
        trapezoid_error = trapezoid - true_integral
        simpson_error = simpson - true_integral
        spec = {
            "spec_version": 1,
            "task_type": "quadrature_error",
            "inputs": {
                "coefficients": coefficients,
                "a": left,
                "b": right,
                "n": subintervals,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "trapezoid",
                    "simpson",
                    "true_integral",
                    "trapezoid_error",
                    "simpson_error",
                    "nodes",
                ],
            },
        }
        answer = json_answer(
            {
                "trapezoid": fraction_text(trapezoid),
                "simpson": fraction_text(simpson),
                "true_integral": fraction_text(true_integral),
                "trapezoid_error": fraction_text(trapezoid_error),
                "simpson_error": fraction_text(simpson_error),
                "nodes": _vector_text(nodes),
            }
        )
        steps = (
            step_text(
                "integrand_values",
                nodes=_vector_text(nodes),
                values=_vector_text(values),
            ),
            step_text("trapezoid_sum", value=fraction_text(trapezoid)),
            step_text("simpson_sum", value=fraction_text(simpson)),
            step_text("true_integral", value=fraction_text(true_integral)),
            step_text(
                "errors",
                trapezoid_error=fraction_text(trapezoid_error),
                simpson_error=fraction_text(simpson_error),
            ),
        )
        structure_key = (
            f"quadrature_error:coefficients={tuple(coefficients)}"
            f":a={left}:b={right}:n={subintervals}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Let f(x) = sum_{p=0}^{d} c_p*x**p, where the ascending integer "
            f"coefficients (c_0,...,c_d) are {values['coefficients']}. "
            f"On [{values['a']},{values['b']}], take n = {values['n']} equal "
            "subintervals (n is even), h = (b-a)/n, and nodes x_i = a+i*h for "
            "i = 0,...,n. The composite trapezoidal approximation is "
            "T = h*((f(x_0)+f(x_n))/2 + sum_{i=1}^{n-1} f(x_i)); the composite "
            "Simpson approximation is S = h/3*(f(x_0)+f(x_n) + 4*sum over odd "
            "i of f(x_i) + 2*sum over even i with 2 <= i <= n-2 of f(x_i)). "
            "Let I = integral_a^b f(x) dx. Return a JSON object with keys "
            "trapezoid (T), simpson (S), true_integral (I), trapezoid_error "
            "(the signed value T-I), simpson_error (the signed value S-I), and "
            "nodes (the list [x_0,...,x_n]). Every numeric entry must be an "
            'exact rational string such as "3" or "-2/7", not a float.'
        )


@register_generator
class QuadratureErrorWordProblemGenerator(QuadratureErrorGenerator):
    generator_id = "msc65_quadrature_error_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A measuring device records a polynomial rate f(x) = sum_p c_p*x**p "
            f"with ascending coefficients {values['coefficients']}. The total "
            f"accumulated quantity over x in [{values['a']},{values['b']}] is "
            f"I = integral f(x) dx. Estimate it using n = {values['n']} equal "
            "panels and nodes x_i = a+i*h, h = (b-a)/n. Use the composite "
            "trapezoidal rule T = h*((f(x_0)+f(x_n))/2 + sum_{i=1}^{n-1} f(x_i)) "
            "and composite Simpson's rule S = h/3*(f(x_0)+f(x_n) + 4*sum over "
            "odd i of f(x_i) + 2*sum over even interior i of f(x_i)); n is even. "
            "Return JSON with keys trapezoid, simpson, true_integral, "
            "trapezoid_error, simpson_error, and nodes = [x_0,...,x_n]. The "
            "errors are signed: trapezoid_error = T-I and simpson_error = S-I. "
            'Write every number as an exact rational string (for example "5" '
            'or "-3/11").'
        )


@register_generator
class IterativeLinearSolverGenerator(L3SpecGenerator):
    generator_id = "msc65_iterative_linear_solver_v1"
    verifier_id = "msc65_iterative_linear_solver_verifier_v1"
    msc_codes = ("65F10",)
    msc_primary = "65"
    branch_name = "numerical_analysis"
    framing_type = "symbolic"
    structure_family = "msc65_iterative_linear_solver_family"
    seed_scope = "msc65_iterative_linear_solver_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        max_blocks = min(3, 1 + difficulty // 3)
        block_count = rng.randint(1, max_blocks)
        u_values: list[Fraction] = []
        v_values: list[Fraction] = []
        for _ in range(block_count):
            denominator = rng.randint(8, 15)
            u_values.append(Fraction(3, denominator))
            v_values.append(Fraction(4, denominator))
        size = 2 * block_count
        scaling = [rng.randint(1, 2 + difficulty) for _ in range(size)]
        bound = 2 + difficulty
        rhs = [rng.randint(-bound, bound) for _ in range(size)]
        initial = [rng.randint(-bound, bound) for _ in range(size)]
        if not any(rhs):
            rhs[rng.randrange(size)] = rng.randint(1, bound)
        if not any(initial):
            initial[rng.randrange(size)] = rng.randint(1, bound)
        iterations = 1 + (difficulty - 1) // 2
        scaling_fraction = [Fraction(value) for value in scaling]
        jacobi_matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
        for block, (u_value, v_value) in enumerate(zip(u_values, v_values, strict=True)):
            row = 2 * block
            jacobi_matrix[row][row] = u_value
            jacobi_matrix[row][row + 1] = v_value
            jacobi_matrix[row + 1][row] = v_value
            jacobi_matrix[row + 1][row + 1] = -u_value
        matrix = [
            [
                scaling_fraction[row]
                * ((Fraction(1) if row == column else Fraction(0)) - jacobi_matrix[row][column])
                for column in range(size)
            ]
            for row in range(size)
        ]
        for row in range(size):
            diagonal_magnitude = abs(matrix[row][row])
            off_diagonal = sum(
                (abs(matrix[row][column]) for column in range(size) if column != row),
                Fraction(0),
            )
            if diagonal_magnitude <= off_diagonal:
                raise ArithmeticError("generated matrix is not strictly diagonally dominant")
        gauss_seidel_matrix = _gauss_seidel_matrix(matrix)
        jacobi_iterates = _jacobi_iterates(
            matrix,
            scaling_fraction,
            rhs,
            initial,
            iterations,
        )
        gauss_seidel_iterates = _gauss_seidel_iterates(
            matrix,
            rhs,
            initial,
            iterations,
        )
        jacobi_radius = _spectral_radius(jacobi_matrix)
        gauss_seidel_radius = _spectral_radius(gauss_seidel_matrix)
        if jacobi_radius >= 1 or gauss_seidel_radius >= 1:
            raise ArithmeticError("iteration matrix has spectral radius at least one")
        jacobi_frobenius = _frobenius_squared(jacobi_matrix)
        gauss_seidel_frobenius = _frobenius_squared(gauss_seidel_matrix)
        spec = {
            "spec_version": 1,
            "task_type": "iterative_linear_solver",
            "inputs": {
                "u": [fraction_text(value) for value in u_values],
                "v": [fraction_text(value) for value in v_values],
                "diagonal": scaling,
                "b": rhs,
                "x0": initial,
                "iterations": iterations,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "jacobi_iterates",
                    "gauss_seidel_iterates",
                    "jacobi_spectral_radius",
                    "gauss_seidel_spectral_radius",
                    "jacobi_frobenius_squared",
                    "gauss_seidel_frobenius_squared",
                ],
            },
        }
        answer = json_answer(
            _iterative_answer(
                jacobi_iterates,
                gauss_seidel_iterates,
                jacobi_radius,
                gauss_seidel_radius,
                jacobi_frobenius,
                gauss_seidel_frobenius,
            )
        )
        steps = _iterative_steps(
            jacobi_matrix,
            gauss_seidel_matrix,
            jacobi_iterates,
            gauss_seidel_iterates,
            jacobi_radius,
            gauss_seidel_radius,
            jacobi_frobenius,
            gauss_seidel_frobenius,
        )
        structure_key = (
            "iterative_linear_solver"
            f":u={tuple(fraction_text(value) for value in u_values)}"
            f":v={tuple(fraction_text(value) for value in v_values)}"
            f":diagonal={tuple(scaling)}:b={tuple(rhs)}"
            f":x0={tuple(initial)}:iterations={iterations}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        block_count = len(values["u"])
        size = 2 * block_count
        scaling = [Fraction(value) for value in values["diagonal"]]
        jacobi_matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
        for block, (u_text, v_text) in enumerate(zip(values["u"], values["v"], strict=True)):
            u_value = Fraction(u_text)
            v_value = Fraction(v_text)
            row = 2 * block
            jacobi_matrix[row][row] = u_value
            jacobi_matrix[row][row + 1] = v_value
            jacobi_matrix[row + 1][row] = v_value
            jacobi_matrix[row + 1][row + 1] = -u_value
        matrix = [
            [
                scaling[row]
                * ((Fraction(1) if row == column else Fraction(0)) - jacobi_matrix[row][column])
                for column in range(size)
            ]
            for row in range(size)
        ]
        return (
            f"Consider the {size} by {size} rational linear system A*x = b with "
            f"A = {json_answer(_matrix_text(matrix))}, b = {values['b']}, and "
            f"initial vector x^(0) = {values['x0']}. A positive diagonal "
            f"preconditioner D = diag({values['diagonal']}) is supplied. Perform "
            f"k = {values['iterations']} full sweeps of each method. Jacobi is "
            "simultaneous and D-preconditioned: x^(m+1) = x^(m) + "
            "D^(-1)*(b-A*x^(m)), so its iteration matrix is "
            "T_J = D^(-1)*(D-A). Gauss-Seidel updates rows in increasing order "
            "using the newest available entries: x_i^(m+1) = (b_i - "
            "sum_{j<i} a_ij*x_j^(m+1) - sum_{j>i} a_ij*x_j^(m))/a_ii; writing "
            "A = D_A-L-U with D_A diagonal and L,U strictly lower/upper "
            "triangular gives T_GS = (D_A-L)^(-1)*U. Record the vector after "
            "each sweep 1 through k. Return one JSON object with keys "
            "jacobi_iterates (list of k vectors), gauss_seidel_iterates (list "
            "of k vectors), jacobi_spectral_radius, gauss_seidel_spectral_radius, "
            "jacobi_frobenius_squared, and gauss_seidel_frobenius_squared. The "
            "spectral radius is max |lambda| over the roots of det(lambda*I-T), "
            "and the squared Frobenius norm is sum_{i,j} T_ij**2. All numbers "
            'must be exact rational strings (for example "2" or "-7/9").'
        )


@register_generator
class IterativeLinearSolverWordProblemGenerator(IterativeLinearSolverGenerator):
    generator_id = "msc65_iterative_linear_solver_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        block_count = len(values["u"])
        size = 2 * block_count
        scaling = [Fraction(value) for value in values["diagonal"]]
        jacobi_matrix = [[Fraction(0) for _ in range(size)] for _ in range(size)]
        for block, (u_text, v_text) in enumerate(zip(values["u"], values["v"], strict=True)):
            u_value = Fraction(u_text)
            v_value = Fraction(v_text)
            row = 2 * block
            jacobi_matrix[row][row] = u_value
            jacobi_matrix[row][row + 1] = v_value
            jacobi_matrix[row + 1][row] = v_value
            jacobi_matrix[row + 1][row + 1] = -u_value
        matrix = [
            [
                scaling[row]
                * ((Fraction(1) if row == column else Fraction(0)) - jacobi_matrix[row][column])
                for column in range(size)
            ]
            for row in range(size)
        ]
        return (
            "A steady-state model produces the rational system A*x = b with "
            f"A = {json_answer(_matrix_text(matrix))}, b = {values['b']}, and "
            f"starting estimate x^(0) = {values['x0']}. Use the supplied "
            f"positive diagonal preconditioner D = diag({values['diagonal']}). "
            f"Run k = {values['iterations']} sweeps. For Jacobi, update all "
            "components simultaneously by x^(m+1) = x^(m) + D^(-1)*(b-A*x^(m)) "
            "(iteration matrix T_J = D^(-1)*(D-A)). For Gauss-Seidel, sweep "
            "rows from first to last with x_i^(m+1) = (b_i - sum_{j<i} "
            "a_ij*x_j^(m+1) - sum_{j>i} a_ij*x_j^(m))/a_ii; its iteration "
            "matrix is T_GS = (D_A-L)^(-1)*U for A = D_A-L-U. Return JSON with "
            "jacobi_iterates, gauss_seidel_iterates (each a list of the k "
            "post-sweep vectors), jacobi_spectral_radius, "
            "gauss_seidel_spectral_radius, jacobi_frobenius_squared, and "
            "gauss_seidel_frobenius_squared. Use rho(T) = max |lambda| over "
            "det(lambda*I-T) = 0 and Frobenius squared = sum_{i,j} T_ij**2, "
            "always as exact rational strings (never floats)."
        )
