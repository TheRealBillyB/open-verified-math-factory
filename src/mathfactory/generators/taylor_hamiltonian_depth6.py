from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_TAYLOR_FIELDS = [
    "gradient",
    "hessian",
    "determinant",
    "trace",
    "classification",
    "is_critical",
]
_HAMILTON_FIELDS = [
    "canonical_equations",
    "poisson_FG",
    "poisson_FH",
    "conserved",
    "evaluations",
]
_QUANTUM_FIELDS = [
    "first_order_shift",
    "second_order_terms",
    "second_order_shift",
    "total_shift",
]

_TAYLOR_OUTPUT = (
    "Return a JSON object with exactly the keys gradient, hessian, determinant, "
    "trace, classification, and is_critical. Encode every rational as a canonical "
    "fraction string, using an integer string when the denominator is 1. The "
    "gradient is [gx, gy] evaluated at the given point, and the hessian is "
    "[[hxx, hxy], [hyx, hyy]] at that point. determinant and trace are the "
    "determinant and trace of that Hessian. classification is one of "
    "strict_local_min, strict_local_max, saddle, or degenerate, and is_critical "
    "is true exactly when both gradient components vanish."
)

_POLYNOMIAL_TERMS_OUTPUT = (
    "Encode each polynomial as a list of [coefficient, [q_power, p_power]] terms, "
    "with coefficients written as canonical rational strings, terms sorted by "
    "increasing power pairs, and zero terms omitted."
)

_HAMILTON_OUTPUT = (
    "Return a JSON object with exactly the keys canonical_equations, poisson_FG, "
    "poisson_FH, conserved, and evaluations. canonical_equations contains q_dot "
    "and p_dot, each encoded as a polynomial term list. "
    + _POLYNOMIAL_TERMS_OUTPUT
    + " poisson_FG and poisson_FH use the same encoding. conserved is true exactly "
    "when the Poisson bracket of F with H is the zero polynomial. evaluations "
    "contains the exact values of H, F, G, and poisson_FG at the given phase point, "
    "under the keys H, F, G, and poisson_FG."
)

_QUANTUM_OUTPUT = (
    "Return a JSON object with exactly the keys first_order_shift, "
    "second_order_terms, second_order_shift, and total_shift. "
    "second_order_terms has one entry for each m different from n, in increasing "
    "m order; each entry contains m, energy_difference equal to E_n - E_m, "
    "numerator equal to V_nm^2, and term equal to that numerator divided by the "
    "energy difference. All rational values are canonical strings."
)

Poly = dict[tuple[int, int], Fraction]


def _fraction_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _clean(terms: Poly) -> Poly:
    return {powers: coefficient for powers, coefficient in terms.items() if coefficient}


def _add_scaled(target: Poly, source: Poly, scale: Fraction) -> None:
    for powers, coefficient in source.items():
        target[powers] = target.get(powers, Fraction(0)) + scale * coefficient
        if not target[powers]:
            del target[powers]


def _multiply(left: Poly, right: Poly) -> Poly:
    product: Poly = {}
    for (left_q, left_p), left_coefficient in left.items():
        for (right_q, right_p), right_coefficient in right.items():
            powers = (left_q + right_q, left_p + right_p)
            product[powers] = (
                product.get(powers, Fraction(0)) + left_coefficient * right_coefficient
            )
    return _clean(product)


def _derivative(terms: Poly, axis: int) -> Poly:
    derivative: Poly = {}
    for (q_power, p_power), coefficient in terms.items():
        power = q_power if axis == 0 else p_power
        if power == 0:
            continue
        powers = (q_power - 1, p_power) if axis == 0 else (q_power, p_power - 1)
        derivative[powers] = derivative.get(powers, Fraction(0)) + power * coefficient
    return _clean(derivative)


def _evaluate(terms: Poly, q_value: Fraction, p_value: Fraction) -> Fraction:
    return sum(
        (
            coefficient * (q_value**q_power) * (p_value**p_power)
            for (q_power, p_power), coefficient in terms.items()
        ),
        Fraction(0),
    )


def _terms_json(terms: Poly) -> list[list[object]]:
    return [
        [fraction_text(terms[powers]), [powers[0], powers[1]]]
        for powers in sorted(terms)
        if terms[powers]
    ]


def _terms_input(terms: Poly) -> list[list[object]]:
    return [
        [_fraction_input(terms[powers]), [powers[0], powers[1]]]
        for powers in sorted(terms)
        if terms[powers]
    ]


def _monomial_text(first_power: int, second_power: int, variables: tuple[str, str]) -> str:
    factors: list[str] = []
    for variable, power in zip(variables, (first_power, second_power), strict=True):
        if power == 1:
            factors.append(variable)
        elif power:
            factors.append(f"{variable}^{power}")
    return "*".join(factors)


def _polynomial_text(terms: Poly, variables: tuple[str, str]) -> str:
    rendered: list[str] = []
    for powers in sorted(terms):
        coefficient = terms[powers]
        if not coefficient:
            continue
        monomial = _monomial_text(powers[0], powers[1], variables)
        if not monomial:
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


def _point_text(point: list[Fraction]) -> str:
    return f"({fraction_text(point[0])}, {fraction_text(point[1])})"


def _random_fraction(
    rng: random.Random,
    bound: int,
    max_denominator: int,
    *,
    nonzero: bool = False,
) -> Fraction:
    numerator = rng.randint(-bound, bound)
    if nonzero and numerator == 0:
        numerator = 1
    return Fraction(numerator, rng.randint(1, max_denominator))


def _taylor_values(
    terms: Poly,
    critical_point: list[Fraction],
) -> tuple[dict[str, object], bool, Fraction, Fraction]:
    x_value, y_value = critical_point
    gradient_x = Fraction(0)
    gradient_y = Fraction(0)
    hxx = Fraction(0)
    hxy = Fraction(0)
    hyy = Fraction(0)
    for (x_power, y_power), coefficient in terms.items():
        if x_power:
            gradient_x += coefficient * x_power * (x_value ** (x_power - 1)) * (y_value**y_power)
        if y_power:
            gradient_y += coefficient * y_power * (x_value**x_power) * (y_value ** (y_power - 1))
        if x_power >= 2:
            hxx += (
                coefficient
                * x_power
                * (x_power - 1)
                * (x_value ** (x_power - 2))
                * (y_value**y_power)
            )
        if x_power >= 1 and y_power >= 1:
            hxy += (
                coefficient
                * x_power
                * y_power
                * (x_value ** (x_power - 1))
                * (y_value ** (y_power - 1))
            )
        if y_power >= 2:
            hyy += (
                coefficient
                * y_power
                * (y_power - 1)
                * (x_value**x_power)
                * (y_value ** (y_power - 2))
            )
    determinant = hxx * hyy - hxy * hxy
    trace = hxx + hyy
    is_critical = gradient_x == 0 and gradient_y == 0
    if not is_critical or determinant == 0:
        classification = "degenerate"
    elif determinant < 0:
        classification = "saddle"
    elif trace > 0:
        classification = "strict_local_min"
    else:
        classification = "strict_local_max"
    answer = {
        "gradient": [fraction_text(gradient_x), fraction_text(gradient_y)],
        "hessian": [
            [fraction_text(hxx), fraction_text(hxy)],
            [fraction_text(hxy), fraction_text(hyy)],
        ],
        "determinant": fraction_text(determinant),
        "trace": fraction_text(trace),
        "classification": classification,
        "is_critical": is_critical,
    }
    return answer, is_critical, determinant, trace


def _expand_shifted(terms: Poly, x_shift: Fraction, y_shift: Fraction) -> Poly:
    expanded: Poly = {}
    for (x_power, y_power), coefficient in terms.items():
        for x_index in range(x_power + 1):
            x_part = math.comb(x_power, x_index) * ((-x_shift) ** (x_power - x_index))
            for y_index in range(y_power + 1):
                y_part = math.comb(y_power, y_index) * ((-y_shift) ** (y_power - y_index))
                powers = (x_index, y_index)
                expanded[powers] = expanded.get(powers, Fraction(0)) + coefficient * x_part * y_part
    return _clean(expanded)


def _taylor_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    coefficient_bound = 1 + difficulty
    denominator_bound = 1 if difficulty <= 2 else 1 + difficulty // 3
    mode = rng.choice(("positive", "negative", "indefinite", "degenerate"))
    quadratic_bound = 1 + difficulty // 2
    if mode in ("positive", "negative"):
        first = rng.randint(1, quadratic_bound)
        second = rng.randint(1, quadratic_bound)
        if mode == "negative":
            first, second = -first, -second
        cross_limit = min(abs(first), abs(second))
        cross = rng.randint(-cross_limit, cross_limit) if difficulty >= 3 else 0
        quadratic: Poly = {
            (2, 0): Fraction(first),
            (1, 1): Fraction(cross),
            (0, 2): Fraction(second),
        }
    elif mode == "indefinite":
        first = rng.randint(1, quadratic_bound)
        second = -rng.randint(1, quadratic_bound)
        cross = rng.randint(-quadratic_bound, quadratic_bound)
        quadratic = {
            (2, 0): Fraction(first),
            (1, 1): Fraction(cross),
            (0, 2): Fraction(second),
        }
    else:
        first = rng.randint(1, quadratic_bound)
        second = rng.randint(1, quadratic_bound)
        cross = 2 * first * second * rng.choice((-1, 1))
        quadratic = {
            (2, 0): Fraction(first * first),
            (1, 1): Fraction(cross),
            (0, 2): Fraction(second * second),
        }
    if difficulty >= 3:
        scale = Fraction(rng.randint(1, coefficient_bound), rng.randint(1, denominator_bound))
        quadratic = {
            powers: coefficient * scale for powers, coefficient in quadratic.items() if coefficient
        }
    shifted: Poly = dict(quadratic)
    shifted[(0, 0)] = _random_fraction(rng, coefficient_bound, denominator_bound)
    max_degree = min(6, 2 + difficulty // 2)
    extra_count = min(5, difficulty // 2)
    extra_powers = [(power, 0) for power in range(3, max_degree + 1)]
    extra_powers += [(0, power) for power in range(3, max_degree + 1)]
    if max_degree >= 3:
        extra_powers += [(2, 1), (1, 2)]
    for _ in range(extra_count):
        if not extra_powers:
            break
        powers = rng.choice(extra_powers)
        shifted[powers] = shifted.get(powers, Fraction(0)) + _random_fraction(
            rng,
            coefficient_bound,
            denominator_bound,
            nonzero=True,
        )
    point_bound = 1 + difficulty // 2
    point_denominator = 1 if difficulty <= 2 else 1 + difficulty // 3
    critical_point = [
        _random_fraction(rng, point_bound, point_denominator),
        _random_fraction(rng, point_bound, point_denominator),
    ]
    if not any(critical_point):
        critical_point[0] = Fraction(1, point_denominator)
    terms = _expand_shifted(shifted, critical_point[0], critical_point[1])
    answer, is_critical, _determinant, _trace = _taylor_values(terms, critical_point)
    if not is_critical:
        raise RuntimeError("shifted Taylor polynomial has a linear term at its center")
    inputs = {
        "terms": _terms_input(terms),
        "critical_point": [_fraction_input(value) for value in critical_point],
    }
    spec = {
        "spec_version": 1,
        "task_type": "taylor_hessian",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_TAYLOR_FIELDS)},
    }
    steps = (
        step_text(
            "polynomial_derivatives",
            gradient=answer["gradient"],
            hessian=answer["hessian"],
        ),
        step_text(
            "hessian_invariants",
            determinant=answer["determinant"],
            trace=answer["trace"],
        ),
        step_text(
            "critical_classification",
            is_critical=answer["is_critical"],
            classification=answer["classification"],
        ),
    )
    structure_key = f"taylor_hessian:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _taylor_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    terms = {
        (int(powers[0]), int(powers[1])): Fraction(coefficient)
        for coefficient, powers in values["terms"]
    }
    point = [Fraction(value) for value in values["critical_point"]]
    return (
        f"Let f(x,y) = {_polynomial_text(terms, ('x', 'y'))}. At the point "
        f"{_point_text(point)}, compute the gradient and Hessian of f, then use the "
        "Hessian to classify the critical point. " + _TAYLOR_OUTPUT
    )


def _taylor_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    terms = {
        (int(powers[0]), int(powers[1])): Fraction(coefficient)
        for coefficient, powers in values["terms"]
    }
    point = [Fraction(value) for value in values["critical_point"]]
    return (
        "A smooth two-variable response surface is modeled by "
        f"f(x,y) = {_polynomial_text(terms, ('x', 'y'))}. A design review is "
        f"centered at {_point_text(point)}. Determine the first- and second-order "
        "behavior there, decide whether the design point is critical, and classify "
        "its local geometry. " + _TAYLOR_OUTPUT
    )


def _random_observable(rng: random.Random, difficulty: int) -> Poly:
    max_degree = min(5, 1 + difficulty // 2)
    term_count = min(6, 1 + difficulty // 3)
    coefficient_bound = 1 + difficulty
    denominator_bound = 1 if difficulty <= 2 else 1 + difficulty // 4
    powers = [
        (q_power, p_power)
        for q_power in range(max_degree + 1)
        for p_power in range(max_degree + 1 - q_power)
        if (q_power, p_power) != (0, 0)
    ]
    rng.shuffle(powers)
    terms: Poly = {}
    if rng.random() < 0.5:
        terms[(0, 0)] = _random_fraction(rng, coefficient_bound, denominator_bound)
    for selected in powers[:term_count]:
        terms[selected] = _random_fraction(
            rng,
            coefficient_bound,
            denominator_bound,
            nonzero=True,
        )
    if not any(q_power or p_power for q_power, p_power in terms):
        terms[(1, 0)] = Fraction(1)
    return _clean(terms)


def _random_hamiltonian(rng: random.Random, difficulty: int) -> Poly:
    max_degree = min(5, 1 + difficulty // 2)
    coefficient_bound = 1 + difficulty
    denominator_bound = 1 if difficulty <= 2 else 1 + difficulty // 4
    terms: Poly = {
        (1, 0): _random_fraction(
            rng,
            coefficient_bound,
            denominator_bound,
            nonzero=True,
        ),
        (0, 1): _random_fraction(
            rng,
            coefficient_bound,
            denominator_bound,
            nonzero=True,
        ),
    }
    if rng.random() < 0.6:
        terms[(0, 0)] = _random_fraction(rng, coefficient_bound, denominator_bound)
    extra_powers = [
        (q_power, p_power)
        for q_power in range(max_degree + 1)
        for p_power in range(max_degree + 1 - q_power)
        if q_power + p_power >= 2
    ]
    rng.shuffle(extra_powers)
    for powers in extra_powers[: difficulty // 2]:
        terms[powers] = _random_fraction(
            rng,
            coefficient_bound,
            denominator_bound,
            nonzero=True,
        )
    return _clean(terms)


def _poisson_bracket(left: Poly, right: Poly) -> Poly:
    first = _multiply(_derivative(left, 0), _derivative(right, 1))
    second = _multiply(_derivative(left, 1), _derivative(right, 0))
    _add_scaled(first, second, Fraction(-1))
    return _clean(first)


def _hamiltonian_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    hamiltonian = _random_hamiltonian(rng, difficulty)
    conserved_requested = rng.random() < 0.5
    coefficient_bound = 1 + difficulty
    denominator_bound = 1 if difficulty <= 2 else 1 + difficulty // 4
    if conserved_requested:
        scale = _random_fraction(
            rng,
            coefficient_bound,
            denominator_bound,
            nonzero=True,
        )
        constant = _random_fraction(rng, coefficient_bound, denominator_bound)
        observable_f = {powers: scale * coefficient for powers, coefficient in hamiltonian.items()}
        observable_f[(0, 0)] = observable_f.get((0, 0), Fraction(0)) + constant
        observable_f = _clean(observable_f)
    else:
        observable_f = _random_observable(rng, difficulty)
        for _ in range(24):
            if _poisson_bracket(observable_f, hamiltonian):
                break
            observable_f = _random_observable(rng, difficulty)
        if not _poisson_bracket(observable_f, hamiltonian):
            observable_f = {(1, 0): Fraction(1)}
    observable_g = _random_observable(rng, difficulty)
    for _ in range(24):
        if _poisson_bracket(observable_f, observable_g):
            break
        observable_g = _random_observable(rng, difficulty)
    if not _poisson_bracket(observable_f, observable_g):
        observable_g = {(0, 1): Fraction(1)}
        if not _poisson_bracket(observable_f, observable_g):
            observable_g = {(1, 0): Fraction(1)}
    q_dot = _derivative(hamiltonian, 1)
    p_dot = {powers: -coefficient for powers, coefficient in _derivative(hamiltonian, 0).items()}
    poisson_fg = _poisson_bracket(observable_f, observable_g)
    poisson_fh = _poisson_bracket(observable_f, hamiltonian)
    point_bound = 1 + difficulty // 2
    phase_point = [
        _random_fraction(rng, point_bound, denominator_bound),
        _random_fraction(rng, point_bound, denominator_bound),
    ]
    conserved = not poisson_fh
    if conserved != conserved_requested:
        raise RuntimeError("Hamiltonian observable construction has the wrong conservation law")
    evaluations = {
        "H": fraction_text(_evaluate(hamiltonian, *phase_point)),
        "F": fraction_text(_evaluate(observable_f, *phase_point)),
        "G": fraction_text(_evaluate(observable_g, *phase_point)),
        "poisson_FG": fraction_text(_evaluate(poisson_fg, *phase_point)),
    }
    canonical_equations = {
        "q_dot": _terms_json(q_dot),
        "p_dot": _terms_json(p_dot),
    }
    answer = {
        "canonical_equations": canonical_equations,
        "poisson_FG": _terms_json(poisson_fg),
        "poisson_FH": _terms_json(poisson_fh),
        "conserved": conserved,
        "evaluations": evaluations,
    }
    inputs = {
        "H": _terms_input(hamiltonian),
        "F": _terms_input(observable_f),
        "G": _terms_input(observable_g),
        "phase_point": [_fraction_input(value) for value in phase_point],
    }
    spec = {
        "spec_version": 1,
        "task_type": "hamiltonian_poisson",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_HAMILTON_FIELDS)},
    }
    steps = (
        step_text("canonical_equations", canonical_equations=canonical_equations),
        step_text(
            "poisson_bracket",
            poisson_FG=answer["poisson_FG"],
            poisson_FH=answer["poisson_FH"],
        ),
        step_text(
            "conservation_and_evaluation",
            conserved=conserved,
            evaluations=evaluations,
        ),
    )
    structure_key = f"hamiltonian_poisson:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _hamiltonian_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    polynomials = {
        name: {
            (int(powers[0]), int(powers[1])): Fraction(coefficient)
            for coefficient, powers in values[name]
        }
        for name in ("H", "F", "G")
    }
    point = [Fraction(value) for value in values["phase_point"]]
    return (
        f"Consider the Hamiltonian H(q,p) = {_polynomial_text(polynomials['H'], ('q', 'p'))} "
        f"and the observables F(q,p) = {_polynomial_text(polynomials['F'], ('q', 'p'))} "
        f"and G(q,p) = {_polynomial_text(polynomials['G'], ('q', 'p'))}. Hamilton's "
        "equations are q_dot = H_p and p_dot = -H_q, and the Poisson bracket is "
        "bracket(A,B) = A_q B_p - A_p B_q. Compute the canonical equations, the "
        f"brackets of F with G and of F with H, decide whether F is conserved, and "
        f"evaluate the requested quantities at phase point {_point_text(point)}. "
        + _HAMILTON_OUTPUT
    )


def _hamiltonian_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    polynomials = {
        name: {
            (int(powers[0]), int(powers[1])): Fraction(coefficient)
            for coefficient, powers in values[name]
        }
        for name in ("H", "F", "G")
    }
    point = [Fraction(value) for value in values["phase_point"]]
    return (
        "A one-degree-of-freedom mechanical system has Hamiltonian "
        f"H(q,p) = {_polynomial_text(polynomials['H'], ('q', 'p'))}. Two phase-space "
        f"observables are F(q,p) = {_polynomial_text(polynomials['F'], ('q', 'p'))} "
        f"and G(q,p) = {_polynomial_text(polynomials['G'], ('q', 'p'))}. Using "
        "q_dot = H_p and p_dot = -H_q together with bracket(A,B) = A_q B_p - A_p B_q, "
        "find the equations of motion and the two brackets, determine whether F is a "
        f"conserved observable, and evaluate everything at {_point_text(point)}. "
        + _HAMILTON_OUTPUT
    )


def _quantum_values(
    energies: list[Fraction],
    perturbation: list[list[Fraction]],
    target: int,
) -> dict[str, object]:
    target_energy = energies[target]
    first_order = perturbation[target][target]
    second_order_terms: list[dict[str, object]] = []
    second_order = Fraction(0)
    for index, energy in enumerate(energies):
        if index == target:
            continue
        difference = target_energy - energy
        numerator = perturbation[target][index] ** 2
        term = numerator / difference
        second_order += term
        second_order_terms.append(
            {
                "m": index,
                "energy_difference": fraction_text(difference),
                "numerator": fraction_text(numerator),
                "term": fraction_text(term),
            }
        )
    return {
        "first_order_shift": fraction_text(first_order),
        "second_order_terms": second_order_terms,
        "second_order_shift": fraction_text(second_order),
        "total_shift": fraction_text(first_order + second_order),
    }


def _quantum_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    size = min(5, 2 + (difficulty - 1) // 2)
    coefficient_bound = 1 + difficulty
    denominator_bound = 1 if difficulty <= 2 else 1 + difficulty // 3
    energy = _random_fraction(rng, coefficient_bound, denominator_bound)
    energies: list[Fraction] = []
    for index in range(size):
        if index:
            energy += _random_fraction(
                rng,
                coefficient_bound,
                denominator_bound,
                nonzero=True,
            )
            if energy <= energies[-1]:
                energy = energies[-1] + Fraction(1, denominator_bound)
        energies.append(energy)
    target = rng.randrange(size)
    perturbation: list[list[Fraction]] = [[Fraction(0) for _ in range(size)] for _ in range(size)]
    for row in range(size):
        perturbation[row][row] = _random_fraction(rng, coefficient_bound, denominator_bound)
        for column in range(row + 1, size):
            value = _random_fraction(rng, coefficient_bound, denominator_bound)
            if row == target or column == target:
                value = _random_fraction(
                    rng,
                    coefficient_bound,
                    denominator_bound,
                    nonzero=True,
                )
            perturbation[row][column] = value
            perturbation[column][row] = value
    answer = _quantum_values(energies, perturbation, target)
    inputs = {
        "diagonal_energies": [_fraction_input(value) for value in energies],
        "V": [[_fraction_input(value) for value in row] for row in perturbation],
        "target": target,
    }
    spec = {
        "spec_version": 1,
        "task_type": "quantum_perturbation",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_QUANTUM_FIELDS)},
    }
    steps = (
        step_text(
            "diagonal_first_order",
            target=target,
            energy=fraction_text(energies[target]),
            first_order_shift=answer["first_order_shift"],
        ),
        step_text(
            "off_diagonal_second_order",
            second_order_terms=answer["second_order_terms"],
            second_order_shift=answer["second_order_shift"],
        ),
        step_text("total_shift", total_shift=answer["total_shift"]),
    )
    structure_key = f"quantum_perturbation:{json_answer(inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _energy_list_text(energies: list[int | str]) -> str:
    return ", ".join(f"E_{index} = {value}" for index, value in enumerate(energies))


def _matrix_text(matrix: list[list[int | str]]) -> str:
    rows = ["(" + ", ".join(str(value) for value in row) + ")" for row in matrix]
    return "(" + ", ".join(rows) + ")"


def _quantum_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        "A finite-dimensional quantum system has an unperturbed diagonal Hamiltonian "
        f"with energies {_energy_list_text(values['diagonal_energies'])}. The real "
        f"symmetric perturbation matrix is V = {_matrix_text(values['V'])}. For the "
        f"zero-based target level n = {values['target']}, use first-order shift "
        "V_nn and second-order shift equal to the sum over m != n of "
        "V_nm^2/(E_n - E_m). Report each off-diagonal contribution and the total "
        "shift through second order. " + _QUANTUM_OUTPUT
    )


def _quantum_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    return (
        "In a spectroscopy model, the unperturbed energy levels are "
        f"{_energy_list_text(values['diagonal_energies'])}, and a symmetric "
        f"perturbation couples them through V = {_matrix_text(values['V'])}. For "
        f"zero-based level n = {values['target']}, apply nondegenerate perturbation "
        "theory: the first-order correction is V_nn, and the second-order correction "
        "is the sum over m != n of V_nm^2/(E_n - E_m). Give the individual "
        "off-diagonal terms and the resulting total shift. " + _QUANTUM_OUTPUT
    )


@register_generator
class TaylorHessianGenerator(L3SpecGenerator):
    generator_id = "msc26_taylor_hessian_v1"
    verifier_id = "msc26_taylor_hessian_verifier_v1"
    msc_codes = ("26E05",)
    msc_primary = "26"
    branch_name = "taylor_hessian"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc26_taylor_hessian_family"
    seed_scope = "msc26_taylor_hessian_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _taylor_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _taylor_symbolic(spec)


@register_generator
class TaylorHessianWordProblemGenerator(TaylorHessianGenerator):
    generator_id = "msc26_taylor_hessian_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _taylor_word(spec)


@register_generator
class HamiltonianPoissonGenerator(L3SpecGenerator):
    generator_id = "msc70_hamiltonian_poisson_v1"
    verifier_id = "msc70_hamiltonian_poisson_verifier_v1"
    msc_codes = ("70H05",)
    msc_primary = "70"
    branch_name = "hamiltonian_poisson"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc70_hamiltonian_poisson_family"
    seed_scope = "msc70_hamiltonian_poisson_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _hamiltonian_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _hamiltonian_symbolic(spec)


@register_generator
class HamiltonianPoissonWordProblemGenerator(HamiltonianPoissonGenerator):
    generator_id = "msc70_hamiltonian_poisson_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _hamiltonian_word(spec)


@register_generator
class QuantumPerturbationGenerator(L3SpecGenerator):
    generator_id = "msc81_quantum_perturbation_v1"
    verifier_id = "msc81_quantum_perturbation_verifier_v1"
    msc_codes = ("81Q15",)
    msc_primary = "81"
    branch_name = "quantum_perturbation"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc81_quantum_perturbation_family"
    seed_scope = "msc81_quantum_perturbation_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _quantum_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _quantum_symbolic(spec)


@register_generator
class QuantumPerturbationWordProblemGenerator(QuantumPerturbationGenerator):
    generator_id = "msc81_quantum_perturbation_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _quantum_word(spec)


__all__ = [
    "HamiltonianPoissonGenerator",
    "HamiltonianPoissonWordProblemGenerator",
    "QuantumPerturbationGenerator",
    "QuantumPerturbationWordProblemGenerator",
    "TaylorHessianGenerator",
    "TaylorHessianWordProblemGenerator",
]
