from __future__ import annotations

import itertools
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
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


def _levi(terms: list[list[object]], point: list[int]) -> list[list[list[str]]]:
    matrix = []
    for first in (0, 2):
        row = []
        for second in (1, 3):
            mixed = _derivative(_derivative(terms, second), first)
            value = sp.expand(_evaluate(mixed, point))
            real = sp.simplify(sp.re(value))
            imaginary = sp.simplify(sp.im(value))
            row.append(
                [
                    fraction_text(Fraction(int(real.p), int(real.q))),
                    fraction_text(Fraction(int(imaginary.p), int(imaginary.q))),
                ]
            )
        matrix.append(row)
    return matrix


@register_generator
class SeveralComplexVariablesGenerator(L3SpecGenerator):
    generator_id = "msc32_wirtinger_levi_v1"
    verifier_id = "msc32_wirtinger_levi_verifier_v1"
    msc_codes = ("32A10", "32W50")
    msc_primary = "32"
    branch_name = "several_complex_variables"
    framing_type = "symbolic"
    structure_family = "msc32_wirtinger_levi_family"
    seed_scope = "msc32_wirtinger_levi_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        degree = 1 + difficulty // 3
        bound = 5 + 5 * difficulty
        holomorphic_only = rng.random() < 0.35
        monomials = [
            powers
            for powers in itertools.product(range(degree + 1), repeat=4)
            if sum(powers) <= degree
            and (not holomorphic_only or (powers[1] == 0 and powers[3] == 0))
        ]
        term_count = min(4 + difficulty, len(monomials))
        powers = rng.sample(monomials, k=term_count)
        terms = [
            [rng.choice([value for value in range(-bound, bound + 1) if value]), list(power)]
            for power in powers
        ]
        point = [
            rng.randint(-bound, bound),
            rng.randint(-bound, bound),
            rng.randint(-bound, bound),
            rng.randint(-bound, bound),
        ]
        dz1 = _derivative(terms, 0)
        dbarz1 = _derivative(terms, 1)
        dz2 = _derivative(terms, 2)
        dbarz2 = _derivative(terms, 3)
        holomorphic = not dbarz1 and not dbarz2
        levi = _levi(terms, point)
        spec = {
            "spec_version": 1,
            "task_type": "wirtinger_levi",
            "inputs": {"terms": terms, "point": point},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "dz1",
                    "dbarz1",
                    "dz2",
                    "dbarz2",
                    "holomorphic",
                    "levi_form",
                ],
            },
        }
        answer = json_answer(
            {
                "dz1": dz1,
                "dbarz1": dbarz1,
                "dz2": dz2,
                "dbarz2": dbarz2,
                "holomorphic": holomorphic,
                "levi_form": levi,
            }
        )
        steps = (
            step_text(
                "wirtinger_derivatives",
                value={"dz1": dz1, "dbarz1": dbarz1, "dz2": dz2, "dbarz2": dbarz2},
            ),
            step_text("holomorphic", value=holomorphic),
            step_text("levi_form", value=levi),
        )
        structure_key = (
            f"wirtinger_levi:terms={tuple((c, tuple(p)) for c, p in terms)}:point={tuple(point)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "In C^2 with independent Wirtinger variables z_1, bar(z_1), z_2, "
            "bar(z_2), a polynomial has terms "
            f"{values['terms']}, where each entry is "
            "[coefficient,[z_1_power,bar_z_1_power,z_2_power,bar_z_2_power]]. "
            "Compute the four first derivatives d/dz_1, d/dbar_z_1, d/dz_2, "
            "d/dbar_z_2 as coefficient lists in the same format, determine "
            "whether the polynomial is holomorphic (both bar derivatives "
            "zero), and evaluate the Levi/complex-Hessian matrix "
            "L_(j,k) = d^2 f/(dz_j dbar_z_k) at the point "
            f"[Re z_1, Im z_1, Re z_2, Im z_2] = {values['point']}. Return a "
            "JSON object with keys dz1, dbarz1, dz2, dbarz2 (term lists), "
            "holomorphic (boolean), and levi_form (2 by 2 row-major matrix "
            "whose entries are [real,imaginary] exact rational pairs)."
        )


@register_generator
class SeveralComplexVariablesWordProblemGenerator(SeveralComplexVariablesGenerator):
    generator_id = "msc32_wirtinger_levi_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A several-complex-variables calculation uses the polynomial "
            f"with monomial terms {values['terms']} in "
            "(z_1,bar(z_1),z_2,bar(z_2)); each term is "
            "[coefficient,[z_1^a,bar_z_1^b,z_2^c,bar_z_2^d]]. Find all "
            "Wirtinger derivatives, decide holomorphicity, and evaluate the "
            "2 by 2 Levi matrix d^2 f/(dz_j dbar_z_k) at "
            f"[Re z_1,Im z_1,Re z_2,Im z_2] = {values['point']}. Return JSON "
            "with keys dz1, dbarz1, dz2, dbarz2 (term lists), holomorphic, "
            "and levi_form (row-major [real,imaginary] exact rational pairs)."
        )
