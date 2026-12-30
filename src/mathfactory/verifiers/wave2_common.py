from __future__ import annotations

from fractions import Fraction
from typing import Any

import sympy as sp

from ..verification import (
    CandidateParseError,
    bounded_fraction_or_none,
    expression_is_zero,
    parse_sympy_expression,
)


def parse_bounded_fraction(value: object) -> Fraction | None:
    return bounded_fraction_or_none(value)


def fraction_value(value: object, *, label: str = "value") -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError(f"{label} must not be boolean")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is None:
            raise CandidateParseError(f"invalid rational {label}")
        return parsed
    raise CandidateParseError(f"{label} must be an exact rational")


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else str(value)


def exact_constant(value: object, *, label: str = "value") -> sp.Expr:
    if isinstance(value, bool):
        raise CandidateParseError(f"{label} must not be boolean")
    if isinstance(value, int):
        return sp.Integer(value)
    if not isinstance(value, str):
        raise CandidateParseError(f"{label} must be an exact constant string")
    expression = parse_sympy_expression(value)
    if expression.free_symbols:
        raise CandidateParseError(f"{label} must not contain variables")
    return expression


def trig_expression_zero(expression: sp.Expr) -> bool:
    """Fast exact zero check for polynomial/trig expressions, with safe fallback."""

    try:
        reduced = sp.trigsimp(sp.expand(expression))
        if reduced == 0:
            return True
        if not reduced.free_symbols:
            return False
        return expression_is_zero(reduced)
    except Exception:
        return False


def require_mapping(spec: object) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise CandidateParseError("problem_spec must be an object")
    return spec
