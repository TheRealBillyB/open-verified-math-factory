from __future__ import annotations

import json
import random
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import Any

import sympy as sp

from ..dedup import canonical_sympy_structure
from ..models import RawProblem
from ..registry import register_generator


def _normalize(values: list[int]) -> tuple[int, ...]:
    divisor = reduce(gcd, (abs(value) for value in values))
    if divisor == 0:
        return tuple(values)
    return tuple(value // divisor for value in values)


@register_generator
class ControllabilityGenerator:
    generator_id = "msc15_93_controllability_v1"
    verifier_id = "msc15_93_controllability_verifier_v1"
    msc_codes = ("15A18", "93B05")
    msc_primary = "93"
    branch_name = "linear_algebra_control_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc15_93_controllability_family"
    seed_scope = "msc15_93_controllability_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = 2 + int(difficulty >= 7)
        bound = 1 + difficulty // 2
        matrix = [[rng.randint(-bound, bound) for _ in range(n)] for _ in range(n)]
        input_vector = [rng.randint(-bound, bound) for _ in range(n)]
        a = sp.Matrix(matrix)
        b = sp.Matrix(input_vector)
        controllability = b
        for _ in range(1, n):
            controllability = controllability.row_join(a * controllability[:, -1])
        rank = controllability.rank()
        spec = {
            "spec_version": 1,
            "task_type": "controllability",
            "inputs": {"A": matrix, "B": input_vector},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["controllable", "rank"],
            },
        }
        answer = json.dumps(
            {"controllable": rank == n, "rank": rank},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"controllability:A={canonical_sympy_structure(a)}:B={tuple(input_vector)}"
        return spec, answer, (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"For x_(k+1) = A x_k + B u_k with A = {values['A']} and "
            f"B = {values['B']}, determine whether the system is controllable. "
            "Return a JSON object with controllable (true/false) and rank."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class ControllabilityWordProblemGenerator(ControllabilityGenerator):
    generator_id = "msc15_93_controllability_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A discrete-time control system has state matrix "
            f"A = {values['A']} and input vector B = {values['B']}. "
            "Can an input sequence steer any initial state to any target? "
            "Return JSON with controllable and the controllability rank."
        )


@register_generator
class BayesianPosteriorGenerator:
    generator_id = "msc60_62_bayes_posterior_v1"
    verifier_id = "msc60_62_bayes_posterior_verifier_v1"
    msc_codes = ("60A05", "62F15")
    msc_primary = "62"
    branch_name = "probability_statistics_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc60_62_bayes_posterior_family"
    seed_scope = "msc60_62_bayes_posterior_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        count = min(2 + difficulty // 4, 4)
        prior = [rng.randint(1, 9) for _ in range(count)]
        likelihood = [rng.randint(1, 9) for _ in range(count)]
        weights = [
            prior_value * likelihood_value
            for prior_value, likelihood_value in zip(prior, likelihood, strict=True)
        ]
        total = sum(weights)
        posterior = [Fraction(weight, total) for weight in weights]
        spec = {
            "spec_version": 1,
            "task_type": "bayes_posterior",
            "inputs": {
                "prior_weights": prior,
                "relative_likelihoods": likelihood,
            },
            "answer_schema": {
                "kind": "json_list",
                "length": count,
                "elements": "exact_rational",
            },
        }
        answer = json.dumps([str(value) for value in posterior], separators=(",", ":"))
        structure_key = (
            f"bayes_posterior:prior={_normalize(prior)}:likelihood={_normalize(likelihood)}"
        )
        return spec, answer, (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        prior = spec["inputs"]["prior_weights"]
        likelihood = spec["inputs"]["relative_likelihoods"]
        return (
            f"Three hypotheses have prior weights {prior}. The observation has "
            f"relative likelihoods {likelihood} under those hypotheses. "
            "Return the posterior probabilities as a JSON list of exact rationals."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class BayesianPosteriorWordProblemGenerator(BayesianPosteriorGenerator):
    generator_id = "msc60_62_bayes_posterior_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        prior = spec["inputs"]["prior_weights"]
        likelihood = spec["inputs"]["relative_likelihoods"]
        return (
            "A medical test has several possible underlying conditions. "
            f"Prior weights are {prior}, and the observed result has relative "
            f"likelihoods {likelihood}. Find the posterior probability of each "
            "condition as a JSON list."
        )


@register_generator
class FourierLinearGenerator:
    generator_id = "msc26_42_fourier_linear_v1"
    verifier_id = "msc26_42_fourier_linear_verifier_v1"
    msc_codes = ("26A33", "42A16")
    msc_primary = "42"
    branch_name = "calculus_fourier_bridge"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc26_42_fourier_linear_family"
    seed_scope = "msc26_42_fourier_linear_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        a = rng.randint(-5, 5)
        b = rng.randint(-5, 5)
        spec = {
            "spec_version": 1,
            "task_type": "fourier_linear",
            "inputs": {"a": a, "b": b, "interval": ["-pi", "pi"]},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["a0", "a1", "b1"],
                "elements": "exact_rational",
            },
        }
        answer = json.dumps(
            {"a0": str(a), "a1": "0", "b1": str(2 * b)},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"fourier_linear:a={a}:b={b}"
        return spec, answer, (), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        a = spec["inputs"]["a"]
        b = spec["inputs"]["b"]
        return (
            f"For f(x) = {a} + ({b})*x on [-pi, pi], find the Fourier "
            "coefficients a0, a1, and b1, where the series is "
            "a0 + a1*cos(x) + b1*sin(x). Return JSON."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class FourierLinearWordProblemGenerator(FourierLinearGenerator):
    generator_id = "msc26_42_fourier_linear_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        a = spec["inputs"]["a"]
        b = spec["inputs"]["b"]
        return (
            "A periodic signal is linear on [-pi, pi], with f(x) = "
            f"{a} + ({b})*x. Find its constant term, first cosine coefficient, "
            "and first sine coefficient as JSON."
        )
