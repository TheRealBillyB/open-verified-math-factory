from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import factorial
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    expressions_equivalent,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase


def _expected_transform(
    coefficients: list[int],
    kind: str,
    a: int,
    b: int,
) -> sp.Expr:
    s = sp.Symbol("s")
    if kind == "polynomial":
        return sum(
            coefficient * factorial(power) / s ** (power + 1)
            for power, coefficient in enumerate(coefficients)
        )
    if kind == "exp":
        return sum(
            coefficient * factorial(power) / (s - a) ** (power + 1)
            for power, coefficient in enumerate(coefficients)
        )
    base = b / ((s - a) ** 2 + b**2) if kind == "exp_sin" else (s - a) / ((s - a) ** 2 + b**2)
    return sum(
        coefficient * (-1) ** power * sp.diff(base, s, power)
        for power, coefficient in enumerate(coefficients)
    )


def _derive_laplace_steps(
    coefficients: list[int],
    kind: str,
    a: int,
    b: int,
    answer: str,
) -> tuple[str, ...]:
    s = sp.Symbol("s")
    steps: list[str] = []
    final_terms: list[sp.Expr] = []
    if kind in {"polynomial", "exp"}:
        unshifted_terms = [
            coefficient * factorial(power) / s ** (power + 1)
            for power, coefficient in enumerate(coefficients)
        ]
        steps.append(
            step_text(
                "laplace_integral_rule",
                formula="L[t**p] = factorial(p)/s**(p+1)",
                terms=[
                    {
                        "power": power,
                        "coefficient": coefficient,
                        "transform": sp.sstr(term),
                    }
                    for power, coefficient, term in zip(
                        range(len(coefficients)),
                        coefficients,
                        unshifted_terms,
                        strict=True,
                    )
                ],
            )
        )
        if kind == "polynomial":
            final_terms = unshifted_terms
        else:
            final_terms = [
                coefficient * factorial(power) / (s - a) ** (power + 1)
                for power, coefficient in enumerate(coefficients)
            ]
            steps.append(
                step_text(
                    "laplace_frequency_shift",
                    rule="F(s-a)",
                    shift=a,
                    terms=[sp.sstr(term) for term in final_terms],
                )
            )
    else:
        unshifted_base = b / (s**2 + b**2) if kind == "exp_sin" else s / (s**2 + b**2)
        base_function = f"sin({b}*t)" if kind == "exp_sin" else f"cos({b}*t)"
        steps.append(
            step_text(
                "laplace_integral_rule",
                base_function=base_function,
                base_transform=sp.sstr(unshifted_base),
            )
        )
        shifted_base = (
            b / ((s - a) ** 2 + b**2) if kind == "exp_sin" else (s - a) / ((s - a) ** 2 + b**2)
        )
        steps.append(
            step_text(
                "laplace_frequency_shift",
                rule="F(s-a)",
                shift=a,
                base_transform=sp.sstr(shifted_base),
            )
        )
        final_terms = [
            coefficient * (-1) ** power * sp.diff(shifted_base, s, power)
            for power, coefficient in enumerate(coefficients)
        ]
        steps.append(
            step_text(
                "laplace_derivative_rule",
                rule="L[t**p*g(t)] = (-1)**p*d^pG/ds^p",
                terms=[
                    {
                        "power": power,
                        "coefficient": coefficient,
                        "transform": sp.sstr(term),
                    }
                    for power, coefficient, term in zip(
                        range(len(coefficients)),
                        coefficients,
                        final_terms,
                        strict=True,
                    )
                ],
            )
        )
    steps.append(
        step_text(
            "laplace_linearity",
            terms=[sp.sstr(term) for term in final_terms],
            value=answer,
        )
    )
    return tuple(steps)


@register_verifier
class LaplaceTransformVerifier(SpecVerifierBase):
    verifier_id = "msc44_laplace_transform_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        coefficients, kind, a, b = self._parse_spec(spec)
        s = sp.Symbol("s")
        candidate = parse_sympy_expression(candidate_answer)
        if not candidate.free_symbols.issubset({s}):
            raise CandidateParseError("transform must be an expression in s")
        expected = _expected_transform(coefficients, kind, a, b)
        if not expressions_equivalent(candidate, expected):
            raise CandidateParseError("candidate is not the Laplace transform")
        expected_steps = _derive_laplace_steps(
            coefficients,
            kind,
            a,
            b,
            sp.sstr(expected if kind in {"polynomial", "exp"} else sp.simplify(expected)),
        )
        verification_level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=verification_level,
            checks=("transform_constructed", "symbolic_equivalence_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[int], str, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "laplace_transform":
            raise CandidateParseError("unexpected task_type for Laplace verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        coefficients = inputs.get("coefficients")
        kind = inputs.get("kind")
        a = inputs.get("a")
        b = inputs.get("b")
        if (
            not isinstance(coefficients, list)
            or not 1 <= len(coefficients) <= 6
            or any(
                isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100
                for value in coefficients
            )
            or coefficients[-1] == 0
        ):
            raise CandidateParseError("coefficients must be a bounded polynomial")
        if kind not in {"polynomial", "exp", "exp_sin", "exp_cos"}:
            raise CandidateParseError("unsupported transform kind")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
            raise CandidateParseError("a and b must be integers")
        if kind == "polynomial" and (a != 0 or b != 0):
            raise CandidateParseError("polynomial transform must have a=b=0")
        if kind == "exp" and b != 0:
            raise CandidateParseError("exponential transform must have b=0")
        if kind in {"exp_sin", "exp_cos"} and b <= 0:
            raise CandidateParseError("trigonometric transform needs positive b")
        return list(coefficients), kind, a, b
