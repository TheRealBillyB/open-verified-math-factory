from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text


def _combine(terms: list[list[object]]) -> list[list[object]]:
    combined: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for coefficient, powers, basis in terms:
        key = (tuple(powers), tuple(basis))
        combined[key] = combined.get(key, 0) + int(coefficient)
    return [
        [coefficient, list(powers), list(basis)]
        for (powers, basis), coefficient in sorted(combined.items())
        if coefficient
    ]


def _parse_form(value: object, dimension: int) -> list[list[object]]:
    if not isinstance(value, list) or len(value) > 40:
        raise CandidateParseError("form must be a bounded term list")
    terms = []
    for term in value:
        if (
            not isinstance(term, list)
            or len(term) != 3
            or isinstance(term[0], bool)
            or not isinstance(term[0], int)
            or not isinstance(term[1], list)
            or len(term[1]) != dimension
            or any(
                isinstance(power, bool) or not isinstance(power, int) or power < 0
                for power in term[1]
            )
            or not isinstance(term[2], list)
            or any(
                isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < dimension
                for index in term[2]
            )
            or term[2] != sorted(set(term[2]))
        ):
            raise CandidateParseError("invalid monomial differential-form term")
        if term[0]:
            terms.append([term[0], list(term[1]), list(term[2])])
    return _combine(terms)


def _wedge(alpha: list[list[object]], beta: list[list[object]]) -> list[list[object]]:
    terms = []
    for a_coefficient, a_powers, a_basis in alpha:
        for b_coefficient, b_powers, b_basis in beta:
            if set(a_basis) & set(b_basis):
                continue
            sequence = [*a_basis, *b_basis]
            inversions = sum(
                1
                for index, value in enumerate(sequence)
                for other in sequence[index + 1 :]
                if value > other
            )
            sign = -1 if inversions % 2 else 1
            powers = [left + right for left, right in zip(a_powers, b_powers, strict=True)]
            terms.append([sign * a_coefficient * b_coefficient, powers, sorted(sequence)])
    return _combine(terms)


def _exterior_derivative(form: list[list[object]]) -> list[list[object]]:
    terms = []
    for coefficient, powers, basis in form:
        for variable in range(len(powers)):
            if powers[variable] == 0 or variable in basis:
                continue
            sign = -1 if sum(1 for value in basis if value < variable) % 2 else 1
            new_powers = list(powers)
            new_powers[variable] -= 1
            terms.append(
                [
                    sign * coefficient * powers[variable],
                    new_powers,
                    sorted([*basis, variable]),
                ]
            )
    return _combine(terms)


@register_verifier
class ExteriorFormsVerifier(L3SpecVerifierBase):
    verifier_id = "msc58_exterior_forms_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "exterior_forms":
            raise CandidateParseError("unexpected task_type for forms verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        alpha_raw = inputs.get("alpha")
        beta_raw = inputs.get("beta")
        omega_raw = inputs.get("omega")
        if not all(isinstance(value, list) for value in (alpha_raw, beta_raw, omega_raw)):
            raise CandidateParseError("forms must be term lists")
        if not alpha_raw or not beta_raw or not omega_raw:
            raise CandidateParseError("forms must be non-empty")
        dimension = len(alpha_raw[0][1]) if isinstance(alpha_raw[0], list) else 0
        if not 1 <= dimension <= 6:
            raise CandidateParseError("invalid form dimension")
        alpha = _parse_form(alpha_raw, dimension)
        beta = _parse_form(beta_raw, dimension)
        omega = _parse_form(omega_raw, dimension)
        wedge = _wedge(alpha, beta)
        derivative = _exterior_derivative(omega)
        d_squared = _exterior_derivative(derivative)
        if d_squared:
            raise CandidateParseError("d^2 is not zero")
        answer = {
            "wedge": wedge,
            "exterior_derivative": derivative,
            "d_squared": d_squared,
        }
        steps = (
            step_text("wedge_product", value=wedge),
            step_text("exterior_derivative", value=derivative),
            step_text("d_squared", value=d_squared),
        )
        return answer, steps
