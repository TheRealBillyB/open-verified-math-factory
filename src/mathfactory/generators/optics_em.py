from __future__ import annotations

import json
import random
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, join_signed_terms


def _vector_steps(
    fields: list[sp.Expr],
    divergence: sp.Expr,
    curl: list[sp.Expr],
) -> tuple[str, ...]:
    x, y, z = sp.symbols("x y z")
    return (
        step_text(
            "divergence_terms",
            terms=[
                sp.sstr(sp.expand(sp.diff(fields[0], x))),
                sp.sstr(sp.expand(sp.diff(fields[1], y))),
                sp.sstr(sp.expand(sp.diff(fields[2], z))),
            ],
        ),
        step_text("divergence", value=sp.sstr(sp.expand(divergence))),
        step_text(
            "curl",
            value=[sp.sstr(sp.expand(component)) for component in curl],
        ),
    )


def _component_text(terms: list[list[int]]) -> str:
    rendered = []
    for coefficient, powers in terms:
        factors = []
        for variable, power in zip(("x", "y", "z"), powers, strict=True):
            if power == 1:
                factors.append(variable)
            elif power > 1:
                factors.append(f"{variable}**{power}")
        if not factors:
            body = str(abs(coefficient))
        else:
            body = "*".join(factors)
            if abs(coefficient) != 1:
                body = f"{abs(coefficient)}*{body}"
        rendered.append(body if coefficient > 0 else f"-{body}")
    return join_signed_terms(rendered)


def _component_terms(
    rng: random.Random,
    max_degree: int,
    term_count: int,
    bound: int,
) -> list[list[int]]:
    chosen: dict[tuple[int, int, int], int] = {}
    attempts = 0
    while len(chosen) < term_count and attempts < 100:
        attempts += 1
        degree = rng.randint(0, max_degree)
        first = rng.randint(0, degree)
        second = rng.randint(0, degree - first)
        powers = (first, second, degree - first - second)
        coefficient = rng.randint(-bound, bound)
        if coefficient:
            chosen[powers] = chosen.get(powers, 0) + coefficient
    return [
        [coefficient, list(powers)] for powers, coefficient in sorted(chosen.items()) if coefficient
    ]


def _component_expression(terms: list[list[int]]) -> sp.Expr:
    x, y, z = sp.symbols("x y z")
    return sum(
        coefficient * x ** powers[0] * y ** powers[1] * z ** powers[2]
        for coefficient, powers in terms
    )


def _components_key(
    components: list[list[list[int]]],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    return tuple(tuple(tuple(term) for term in component) for component in components)


@register_generator
class VectorFieldDivCurlGenerator(L2SpecGenerator):
    generator_id = "msc78_vector_field_div_curl_v1"
    verifier_id = "msc78_vector_field_div_curl_verifier_v1"
    msc_codes = ("78A25",)
    msc_primary = "78"
    branch_name = "optics_electromagnetism"
    framing_type = "symbolic"
    structure_family = "msc78_vector_field_div_curl_family"
    seed_scope = "msc78_vector_field_div_curl_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        max_degree = 1 + (difficulty - 1) // 3
        term_count = 2 + difficulty // 2
        bound = 1 + difficulty
        components = [_component_terms(rng, max_degree, term_count, bound) for _ in range(3)]
        fields = [_component_expression(terms) for terms in components]
        x, y, z = sp.symbols("x y z")
        divergence = sp.diff(fields[0], x) + sp.diff(fields[1], y) + sp.diff(fields[2], z)
        curl = [
            sp.diff(fields[2], y) - sp.diff(fields[1], z),
            sp.diff(fields[0], z) - sp.diff(fields[2], x),
            sp.diff(fields[1], x) - sp.diff(fields[0], y),
        ]
        spec = {
            "spec_version": 1,
            "task_type": "vector_field_div_curl",
            "inputs": {"components": components},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["divergence", "curl"],
            },
        }
        answer = json.dumps(
            {
                "divergence": sp.sstr(sp.expand(divergence)),
                "curl": [sp.sstr(sp.expand(component)) for component in curl],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"vector_field_div_curl:components={_components_key(components)}"
        return spec, answer, _vector_steps(fields, divergence, curl), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        components = spec["inputs"]["components"]
        p_text = _component_text(components[0])
        q_text = _component_text(components[1])
        r_text = _component_text(components[2])
        return (
            "A static vector field in Cartesian coordinates has components "
            f"P(x,y,z) = {p_text}, Q(x,y,z) = {q_text}, and "
            f"R(x,y,z) = {r_text}. Compute div(F) = P_x + Q_y + R_z and "
            "curl(F) = (R_y - Q_z, P_z - R_x, Q_x - P_y). Return a JSON "
            "object with keys divergence (an exact expression in x, y, z) and "
            "curl (a list of three exact expressions in component order)."
        )


@register_generator
class VectorFieldDivCurlWordProblemGenerator(VectorFieldDivCurlGenerator):
    generator_id = "msc78_vector_field_div_curl_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        components = spec["inputs"]["components"]
        p_text = _component_text(components[0])
        q_text = _component_text(components[1])
        r_text = _component_text(components[2])
        return (
            "A dimensionless static electromagnetic field has components "
            f"P(x,y,z) = {p_text}, Q(x,y,z) = {q_text}, and "
            f"R(x,y,z) = {r_text}. Using the standard right-handed x, y, z "
            "convention, compute its divergence and curl. Return JSON with "
            "keys divergence (exact expression in x, y, z) and curl (three "
            "exact expressions in component order)."
        )
