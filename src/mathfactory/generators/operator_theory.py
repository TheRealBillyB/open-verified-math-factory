from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


@register_generator
class RayleighQuotientGenerator(L2SpecGenerator):
    generator_id = "msc47_rayleigh_quotient_v1"
    verifier_id = "msc47_rayleigh_quotient_verifier_v1"
    msc_codes = ("47A10",)
    msc_primary = "47"
    branch_name = "operator_theory"
    framing_type = "symbolic"
    structure_family = "msc47_rayleigh_quotient_family"
    seed_scope = "msc47_rayleigh_quotient_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 + difficulty // 3
        bound = 1 + difficulty // 2
        matrix = [[rng.randint(-bound, bound) for _ in range(size)] for _ in range(size)]
        for row in range(size):
            for column in range(row + 1, size):
                matrix[row][column] = matrix[column][row]
        vector = [rng.randint(-bound, bound) for _ in range(size)]
        if not any(vector):
            vector[rng.randrange(size)] = 1
        norm_squared = sum(value * value for value in vector)
        product = [
            sum(matrix[row][column] * vector[column] for column in range(size))
            for row in range(size)
        ]
        numerator = sum(vector[index] * product[index] for index in range(size))
        rayleigh = Fraction(numerator, norm_squared)
        residual_squared = sum(
            (product[index] - rayleigh * vector[index]) ** 2 for index in range(size)
        )
        is_eigenvector = residual_squared == 0
        residual_vector = [product[index] - rayleigh * vector[index] for index in range(size)]
        product_norm_squared = sum(Fraction(value * value) for value in product)
        rayleigh_squared_norm = rayleigh * rayleigh * norm_squared
        variational_identity = product_norm_squared - rayleigh_squared_norm == residual_squared
        steps = (
            step_text(
                "operator_action",
                product=product,
                norm_squared=norm_squared,
                quadratic_form=numerator,
            ),
            step_text(
                "rayleigh_quotient",
                numerator=numerator,
                denominator=norm_squared,
                rayleigh=fraction_text(rayleigh),
                residual_vector=[fraction_text(value) for value in residual_vector],
            ),
            step_text(
                "variational_check",
                product_norm_squared=fraction_text(product_norm_squared),
                rayleigh_squared_norm=fraction_text(rayleigh_squared_norm),
                residual_squared=fraction_text(residual_squared),
                identity_verified=variational_identity,
            ),
            step_text(
                "eigenvector_check",
                is_eigenvector=is_eigenvector,
                eigenvalue=fraction_text(rayleigh) if is_eigenvector else None,
            ),
        )
        spec = {
            "spec_version": 1,
            "task_type": "rayleigh_quotient",
            "inputs": {"matrix": matrix, "vector": vector},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["rayleigh", "residual_squared", "is_eigenvector"],
            },
        }
        answer = json.dumps(
            {
                "rayleigh": fraction_text(rayleigh),
                "residual_squared": fraction_text(residual_squared),
                "is_eigenvector": is_eigenvector,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"rayleigh_quotient:matrix={tuple(tuple(row) for row in matrix)}:vector={tuple(vector)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Let A = {values['matrix']} be a real symmetric operator and "
            f"x = {values['vector']} a nonzero vector. Using the standard "
            "Euclidean inner product, compute rho = (x^T A x)/(x^T x), the "
            "squared residual ||A x - rho*x||^2, and whether x is an "
            "eigenvector. Return a JSON object with keys rayleigh (exact "
            "rational), residual_squared (exact rational), and is_eigenvector "
            "(true/false)."
        )


@register_generator
class RayleighQuotientWordProblemGenerator(RayleighQuotientGenerator):
    generator_id = "msc47_rayleigh_quotient_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A finite-dimensional self-adjoint operator has matrix "
            f"A = {values['matrix']}. For the nonzero state "
            f"x = {values['vector']}, find its Rayleigh quotient rho, the "
            "squared residual ||A x - rho*x||^2, and whether the state is an "
            "eigenstate. Return JSON with keys rayleigh, residual_squared, and "
            "is_eigenvector (true/false), with exact rational scalar values."
        )
