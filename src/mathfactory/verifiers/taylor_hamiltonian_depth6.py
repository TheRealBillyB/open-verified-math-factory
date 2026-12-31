from __future__ import annotations

import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text

_MAX_TAYLOR_TERMS = 192
_MAX_HAMILTON_TERMS = 96
_MAX_POLYNOMIAL_POWER = 8
_MAX_PRODUCT_TERMS = 2048
_MAX_POLYNOMIAL_NUMERATOR = 2_000_000_000
_MAX_POLYNOMIAL_DENOMINATOR = 100_000_000
_MAX_ENERGIES = 6
_MAX_MATRIX_ENTRY_NUMERATOR = 1_000_000
_MAX_MATRIX_ENTRY_DENOMINATOR = 10_000
_MAX_PHASE_NUMERATOR = 100_000
_MAX_PHASE_DENOMINATOR = 1_000
_RATIONAL_TEXT = re.compile(r"[+-]?\d+(?:/[+-]?\d+)?")

Poly = dict[tuple[int, int], Fraction]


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


def _fraction(
    value: object,
    *,
    label: str,
    numerator_bound: int = 1_000_000,
    denominator_bound: int = 10_000,
) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError(f"{label} must not be boolean")
    if isinstance(value, int):
        parsed = Fraction(value)
    elif isinstance(value, str):
        if len(value) > 256 or not _RATIONAL_TEXT.fullmatch(value):
            raise CandidateParseError(f"{label} must be an exact rational")
        try:
            parsed = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise CandidateParseError(f"{label} must be an exact rational") from exc
    else:
        raise CandidateParseError(f"{label} must be an exact rational")
    if abs(parsed.numerator) > numerator_bound:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= parsed.denominator <= denominator_bound:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    return parsed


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


def _text(value: Fraction) -> str:
    return fraction_text(value)


def _terms_json(terms: Poly) -> list[list[object]]:
    return [
        [_text(terms[powers]), [powers[0], powers[1]]] for powers in sorted(terms) if terms[powers]
    ]


def _clean(terms: Poly) -> Poly:
    return {powers: coefficient for powers, coefficient in terms.items() if coefficient}


def _parse_terms(
    value: object,
    *,
    label: str,
    max_terms: int,
) -> Poly:
    if not isinstance(value, list) or len(value) > max_terms:
        raise CandidateParseError(f"{label} must be a bounded term list")
    terms: Poly = {}
    for index, raw_term in enumerate(value):
        if not isinstance(raw_term, list) or len(raw_term) != 2:
            raise CandidateParseError(f"{label}[{index}] must be [coefficient, powers]")
        coefficient = _fraction(
            raw_term[0],
            label=f"{label}[{index}] coefficient",
            numerator_bound=_MAX_POLYNOMIAL_NUMERATOR,
            denominator_bound=_MAX_POLYNOMIAL_DENOMINATOR,
        )
        raw_powers = raw_term[1]
        if not isinstance(raw_powers, list) or len(raw_powers) != 2:
            raise CandidateParseError(f"{label}[{index}] powers must be a pair")
        first_power = _integer(
            raw_powers[0],
            label=f"{label}[{index}] first power",
            minimum=0,
            maximum=_MAX_POLYNOMIAL_POWER,
        )
        second_power = _integer(
            raw_powers[1],
            label=f"{label}[{index}] second power",
            minimum=0,
            maximum=_MAX_POLYNOMIAL_POWER,
        )
        powers = (first_power, second_power)
        terms[powers] = terms.get(powers, Fraction(0)) + coefficient
    return _clean(terms)


def _parse_point(
    value: object,
    *,
    label: str,
    numerator_bound: int,
    denominator_bound: int,
) -> list[Fraction]:
    if not isinstance(value, list) or len(value) != 2:
        raise CandidateParseError(f"{label} must be a pair")
    return [
        _fraction(
            item,
            label=f"{label}[{index}]",
            numerator_bound=numerator_bound,
            denominator_bound=denominator_bound,
        )
        for index, item in enumerate(value)
    ]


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
        "gradient": [_text(gradient_x), _text(gradient_y)],
        "hessian": [
            [_text(hxx), _text(hxy)],
            [_text(hxy), _text(hyy)],
        ],
        "determinant": _text(determinant),
        "trace": _text(trace),
        "classification": classification,
        "is_critical": is_critical,
    }
    return answer, is_critical, determinant, trace


@register_verifier
class TaylorHessianVerifier(L3SpecVerifierBase):
    verifier_id = "msc26_taylor_hessian_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "taylor_hessian")
        raw_terms = inputs.get("terms")
        if raw_terms is None:
            raw_terms = inputs.get("polynomial_terms")
        terms = _parse_terms(
            raw_terms,
            label="terms",
            max_terms=_MAX_TAYLOR_TERMS,
        )
        critical_point = _parse_point(
            inputs.get("critical_point"),
            label="critical_point",
            numerator_bound=_MAX_PHASE_NUMERATOR,
            denominator_bound=_MAX_PHASE_DENOMINATOR,
        )
        if not terms:
            raise CandidateParseError("the polynomial must not be zero")
        answer, _is_critical, _determinant, _trace = _taylor_values(terms, critical_point)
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
        return answer, steps


def _multiply(left: Poly, right: Poly) -> Poly:
    if len(left) * len(right) > _MAX_PRODUCT_TERMS * 4:
        raise CandidateParseError("polynomial product exceeds the verifier budget")
    product: Poly = {}
    for (left_q, left_p), left_coefficient in left.items():
        for (right_q, right_p), right_coefficient in right.items():
            powers = (left_q + right_q, left_p + right_p)
            product[powers] = (
                product.get(powers, Fraction(0)) + left_coefficient * right_coefficient
            )
    if len(product) > _MAX_PRODUCT_TERMS:
        raise CandidateParseError("polynomial product has too many terms")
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
    total = Fraction(0)
    for (q_power, p_power), coefficient in terms.items():
        total += coefficient * (q_value**q_power) * (p_value**p_power)
        if abs(total.numerator).bit_length() > 20_000 or total.denominator.bit_length() > 20_000:
            raise CandidateParseError("polynomial evaluation exceeds the verifier budget")
    return total


def _poisson_bracket(left: Poly, right: Poly) -> Poly:
    first = _multiply(_derivative(left, 0), _derivative(right, 1))
    second = _multiply(_derivative(left, 1), _derivative(right, 0))
    for powers, coefficient in second.items():
        first[powers] = first.get(powers, Fraction(0)) - coefficient
    return _clean(first)


@register_verifier
class HamiltonianPoissonVerifier(L3SpecVerifierBase):
    verifier_id = "msc70_hamiltonian_poisson_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "hamiltonian_poisson")
        hamiltonian = _parse_terms(
            inputs.get("H"),
            label="H",
            max_terms=_MAX_HAMILTON_TERMS,
        )
        observable_f = _parse_terms(
            inputs.get("F"),
            label="F",
            max_terms=_MAX_HAMILTON_TERMS,
        )
        observable_g = _parse_terms(
            inputs.get("G"),
            label="G",
            max_terms=_MAX_HAMILTON_TERMS,
        )
        phase_point = _parse_point(
            inputs.get("phase_point"),
            label="phase_point",
            numerator_bound=_MAX_PHASE_NUMERATOR,
            denominator_bound=_MAX_PHASE_DENOMINATOR,
        )
        if not hamiltonian:
            raise CandidateParseError("H must be a nonzero polynomial")
        q_dot = _derivative(hamiltonian, 1)
        p_dot = {
            powers: -coefficient for powers, coefficient in _derivative(hamiltonian, 0).items()
        }
        poisson_fg = _poisson_bracket(observable_f, observable_g)
        poisson_fh = _poisson_bracket(observable_f, hamiltonian)
        conserved = not poisson_fh
        evaluations = {
            "H": _text(_evaluate(hamiltonian, *phase_point)),
            "F": _text(_evaluate(observable_f, *phase_point)),
            "G": _text(_evaluate(observable_g, *phase_point)),
            "poisson_FG": _text(_evaluate(poisson_fg, *phase_point)),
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
        return answer, steps


@register_verifier
class QuantumPerturbationVerifier(L3SpecVerifierBase):
    verifier_id = "msc81_quantum_perturbation_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "quantum_perturbation")
        raw_energies = inputs.get("diagonal_energies")
        if raw_energies is None:
            raw_energies = inputs.get("E0")
        if not isinstance(raw_energies, list) or not 1 <= len(raw_energies) <= _MAX_ENERGIES:
            raise CandidateParseError("diagonal_energies must be a bounded nonempty list")
        energies = [
            _fraction(
                value,
                label=f"diagonal_energies[{index}]",
                numerator_bound=_MAX_MATRIX_ENTRY_NUMERATOR,
                denominator_bound=_MAX_MATRIX_ENTRY_DENOMINATOR,
            )
            for index, value in enumerate(raw_energies)
        ]
        if len(set(energies)) != len(energies):
            raise CandidateParseError("the unperturbed spectrum must be nondegenerate")
        target = _integer(
            inputs.get("target"),
            label="target",
            minimum=0,
            maximum=len(energies) - 1,
        )
        raw_matrix = inputs.get("V")
        if not isinstance(raw_matrix, list) or len(raw_matrix) != len(energies):
            raise CandidateParseError("V must be a square matrix matching the spectrum")
        perturbation: list[list[Fraction]] = []
        for row_index, raw_row in enumerate(raw_matrix):
            if not isinstance(raw_row, list) or len(raw_row) != len(energies):
                raise CandidateParseError("V must be a square matrix matching the spectrum")
            perturbation.append(
                [
                    _fraction(
                        value,
                        label=f"V[{row_index}][{column_index}]",
                        numerator_bound=_MAX_MATRIX_ENTRY_NUMERATOR,
                        denominator_bound=_MAX_MATRIX_ENTRY_DENOMINATOR,
                    )
                    for column_index, value in enumerate(raw_row)
                ]
            )
        for row in range(len(energies)):
            for column in range(row + 1, len(energies)):
                if perturbation[row][column] != perturbation[column][row]:
                    raise CandidateParseError("V must be symmetric")
        target_energy = energies[target]
        first_order = perturbation[target][target]
        second_order_terms: list[dict[str, object]] = []
        second_order = Fraction(0)
        for index, energy in enumerate(energies):
            if index == target:
                continue
            difference = target_energy - energy
            if difference == 0:
                raise CandidateParseError("a perturbation denominator is zero")
            numerator = perturbation[target][index] ** 2
            term = numerator / difference
            second_order += term
            second_order_terms.append(
                {
                    "m": index,
                    "energy_difference": _text(difference),
                    "numerator": _text(numerator),
                    "term": _text(term),
                }
            )
        answer = {
            "first_order_shift": _text(first_order),
            "second_order_terms": second_order_terms,
            "second_order_shift": _text(second_order),
            "total_shift": _text(first_order + second_order),
        }
        steps = (
            step_text(
                "diagonal_first_order",
                target=target,
                energy=_text(target_energy),
                first_order_shift=answer["first_order_shift"],
            ),
            step_text(
                "off_diagonal_second_order",
                second_order_terms=second_order_terms,
                second_order_shift=answer["second_order_shift"],
            ),
            step_text("total_shift", total_shift=answer["total_shift"]),
        )
        return answer, steps


__all__ = [
    "HamiltonianPoissonVerifier",
    "QuantumPerturbationVerifier",
    "TaylorHessianVerifier",
]
