from __future__ import annotations

import random
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text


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
            terms.append(
                [
                    sign * a_coefficient * b_coefficient,
                    powers,
                    sorted(sequence),
                ]
            )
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
            new_basis = sorted([*basis, variable])
            terms.append(
                [
                    sign * coefficient * powers[variable],
                    new_powers,
                    new_basis,
                ]
            )
    return _combine(terms)


def _random_powers(rng: random.Random, dimension: int, degree: int) -> list[int]:
    powers = [0] * dimension
    for _ in range(degree):
        powers[rng.randrange(dimension)] += 1
    return powers


def _random_form(
    rng: random.Random,
    dimension: int,
    form_degree: int,
    term_count: int,
    monomial_degree: int,
    bound: int,
) -> list[list[object]]:
    terms = {}
    attempts = 0
    while len(terms) < term_count and attempts < 200:
        attempts += 1
        powers = _random_powers(rng, dimension, monomial_degree)
        basis = sorted(rng.sample(range(dimension), form_degree))
        coefficient = rng.choice([value for value in range(-bound, bound + 1) if value])
        terms[(tuple(powers), tuple(basis))] = coefficient
    return [
        [coefficient, list(powers), list(basis)]
        for (powers, basis), coefficient in sorted(terms.items())
    ]


@register_generator
class ExteriorFormsGenerator(L3SpecGenerator):
    generator_id = "msc58_exterior_forms_v1"
    verifier_id = "msc58_exterior_forms_verifier_v1"
    msc_codes = ("58A10", "58A12")
    msc_primary = "58"
    branch_name = "global_analysis"
    framing_type = "symbolic"
    structure_family = "msc58_exterior_forms_family"
    seed_scope = "msc58_exterior_forms_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        dimension = 2 + difficulty // 5
        term_count = 2 + difficulty // 2
        monomial_degree = 1 + difficulty // 3
        bound = 5 + 5 * difficulty
        alpha_degree = 1 + (difficulty // 4) % (dimension - 1)
        beta_degree = 1 + ((difficulty + 1) // 4) % (dimension - alpha_degree)
        omega_degree = 1 + ((difficulty + 2) // 4) % dimension
        alpha = _random_form(rng, dimension, alpha_degree, term_count, monomial_degree, bound)
        beta = _random_form(rng, dimension, beta_degree, term_count, monomial_degree, bound)
        omega = _random_form(rng, dimension, omega_degree, term_count, monomial_degree, bound)
        wedge = _wedge(alpha, beta)
        derivative = _exterior_derivative(omega)
        d_squared = _exterior_derivative(derivative)
        if d_squared:
            raise RuntimeError("d^2 is not zero")
        spec = {
            "spec_version": 1,
            "task_type": "exterior_forms",
            "inputs": {
                "alpha": alpha,
                "beta": beta,
                "omega": omega,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["wedge", "exterior_derivative", "d_squared"],
            },
        }
        answer = json_answer(
            {
                "wedge": wedge,
                "exterior_derivative": derivative,
                "d_squared": d_squared,
            }
        )
        steps = (
            step_text("wedge_product", value=wedge),
            step_text("exterior_derivative", value=derivative),
            step_text("d_squared", value=d_squared),
        )
        structure_key = (
            f"exterior_forms:alpha={tuple((c, tuple(p), tuple(b)) for c, p, b in alpha)}"
            f":beta={tuple((c, tuple(p), tuple(b)) for c, p, b in beta)}"
            f":omega={tuple((c, tuple(p), tuple(b)) for c, p, b in omega)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "On R^n with coordinates x_0,...,x_(n-1), a monomial "
            "differential form term is written "
            "[coefficient,[p_0,...,p_(n-1)],[i_1,...,i_k]], meaning "
            "coefficient*x_0^p_0*...*dx_(i_1)^...^dx_(i_k), with basis "
            "indices 0-based and strictly increasing. Forms are "
            f"alpha = {values['alpha']}, beta = {values['beta']}, and "
            f"omega = {values['omega']}. Compute alpha^beta (the exterior "
            "product), d(omega), and d^2(omega). Combine duplicate "
            "powers/bases, omit zero coefficients, and order terms "
            "lexicographically by (powers,basis). Return a JSON object with "
            "keys wedge, exterior_derivative, and d_squared, each a canonical "
            "term list."
        )


@register_generator
class ExteriorFormsWordProblemGenerator(ExteriorFormsGenerator):
    generator_id = "msc58_exterior_forms_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A global-analysis calculation uses monomial differential forms "
            "on R^n. A term [c,[p_0,...,p_(n-1)],[i_1,...,i_k]] means "
            "c*x_0^p_0*...*dx_(i_1)^...^dx_(i_k), with 0-based increasing "
            f"basis indices. Given alpha = {values['alpha']}, "
            f"beta = {values['beta']}, and omega = {values['omega']}, find "
            "the exterior product alpha^beta, the exterior derivative "
            "d(omega), and d^2(omega). Combine like terms, omit zeros, and "
            "sort by (powers,basis). Return JSON with keys wedge, "
            "exterior_derivative, and d_squared, each a canonical term list."
        )
