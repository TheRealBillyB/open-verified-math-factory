from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text


def _combine(terms: list[list[object]]) -> list[list[object]]:
    combined: dict[tuple[int, int, int, int], int] = {}
    for coefficient, powers in terms:
        key = tuple(powers)
        combined[key] = combined.get(key, 0) + int(coefficient)
    return [
        [coefficient, list(powers)]
        for powers, coefficient in sorted(combined.items())
        if coefficient
    ]


def _parse_terms(value: object) -> list[list[object]]:
    if not isinstance(value, list) or len(value) > 64:
        raise CandidateParseError("polynomial terms must be a bounded list")
    terms = []
    for term in value:
        if (
            not isinstance(term, list)
            or len(term) != 2
            or isinstance(term[0], bool)
            or not isinstance(term[0], int)
            or not isinstance(term[1], list)
            or len(term[1]) != 4
            or any(
                isinstance(power, bool) or not isinstance(power, int) or power < 0
                for power in term[1]
            )
        ):
            raise CandidateParseError("invalid polynomial term")
        if term[0]:
            terms.append([term[0], list(term[1])])
    return _combine(terms)


def _derivative(terms: list[list[object]], variable: int) -> list[list[object]]:
    result = []
    for coefficient, powers in terms:
        if powers[variable] == 0:
            continue
        new_powers = list(powers)
        new_powers[variable] -= 1
        result.append([coefficient * powers[variable], new_powers])
    return _combine(result)


def _evaluate(terms: list[list[object]], point: list[int]) -> sp.Expr:
    z1 = point[0] + sp.I * point[1]
    z2 = point[2] + sp.I * point[3]
    values = (z1, sp.conjugate(z1), z2, sp.conjugate(z2))
    result = 0
    for coefficient, powers in terms:
        term = coefficient
        for value, power in zip(values, powers, strict=True):
            term *= value**power
        result += term
    return sp.expand(result)


def _pair(value: sp.Expr) -> list[str]:
    real = sp.simplify(sp.re(value))
    imaginary = sp.simplify(sp.im(value))
    if not real.is_Rational or not imaginary.is_Rational:
        raise CandidateParseError("Levi entry is not an exact Gaussian rational")
    return [
        fraction_text(Fraction(int(real.p), int(real.q))),
        fraction_text(Fraction(int(imaginary.p), int(imaginary.q))),
    ]


def _levi(terms: list[list[object]], point: list[int]) -> list[list[list[str]]]:
    matrix = []
    for first in (0, 2):
        row = []
        for second in (1, 3):
            mixed = _derivative(_derivative(terms, second), first)
            row.append(_pair(_evaluate(mixed, point)))
        matrix.append(row)
    return matrix


@register_verifier
class SeveralComplexVariablesVerifier(L3SpecVerifierBase):
    verifier_id = "msc32_wirtinger_levi_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "wirtinger_levi":
            raise CandidateParseError("unexpected task_type for SCV verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        terms = _parse_terms(inputs.get("terms"))
        point = inputs.get("point")
        if (
            not isinstance(point, list)
            or len(point) != 4
            or any(isinstance(value, bool) or not isinstance(value, int) for value in point)
        ):
            raise CandidateParseError("point must contain four integers")
        dz1 = _derivative(terms, 0)
        dbarz1 = _derivative(terms, 1)
        dz2 = _derivative(terms, 2)
        dbarz2 = _derivative(terms, 3)
        holomorphic = not dbarz1 and not dbarz2
        levi = _levi(terms, point)
        answer = {
            "dz1": dz1,
            "dbarz1": dbarz1,
            "dz2": dz2,
            "dbarz2": dbarz2,
            "holomorphic": holomorphic,
            "levi_form": levi,
        }
        steps = (
            step_text(
                "wirtinger_derivatives",
                value={"dz1": dz1, "dbarz1": dbarz1, "dz2": dz2, "dbarz2": dbarz2},
            ),
            step_text("holomorphic", value=holomorphic),
            step_text("levi_form", value=levi),
        )
        return answer, steps
