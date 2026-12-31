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
from .batch4_common import step_text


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
        matrix_values = [[int(value) for value in row] for row in controllability.tolist()]
        gramian = controllability * controllability.T
        gramian_values = [[int(value) for value in row] for row in gramian.tolist()]
        steps = (
            step_text("controllability_matrix", matrix=matrix_values),
            step_text(
                "controllability_gramian",
                gramian=gramian_values,
                determinant=int(gramian.det()),
                rank=int(gramian.rank()),
            ),
            step_text(
                "controllability_rank",
                rank=int(rank),
                state_dimension=n,
                controllable=rank == n,
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"For x_(k+1) = A x_k + B u_k with A = {values['A']} and "
            f"B = {values['B']}, determine whether the system is controllable. "
            "Return a JSON object with keys controllable (true/false) and rank."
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
            "Return a JSON object with keys controllable (true/false) and rank."
        )


def _bayes_steps(prior: list[int], likelihood: list[int]) -> tuple[str, ...]:
    weights = [
        prior_value * likelihood_value
        for prior_value, likelihood_value in zip(prior, likelihood, strict=True)
    ]
    total = sum(weights)
    posterior = [Fraction(weight, total) for weight in weights]
    return (
        step_text(
            "unnormalized_posterior_weights",
            hypotheses=[
                {
                    "prior": prior_value,
                    "likelihood": likelihood_value,
                    "weight": weight,
                }
                for prior_value, likelihood_value, weight in zip(
                    prior,
                    likelihood,
                    weights,
                    strict=True,
                )
            ],
            total=total,
        ),
        step_text(
            "posterior_normalization",
            posterior=[str(value) for value in posterior],
            total_probability=str(sum(posterior, Fraction(0))),
        ),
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
        return spec, answer, _bayes_steps(prior, likelihood), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        prior = spec["inputs"]["prior_weights"]
        likelihood = spec["inputs"]["relative_likelihoods"]
        count = len(prior)
        return (
            f"{count} hypotheses have prior weights {prior}. The observation has "
            f"relative likelihoods {likelihood} under those hypotheses. "
            "Return the posterior probabilities as a JSON list of exact rationals "
            "in the same order as the hypotheses."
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
        count = len(prior)
        return (
            f"A medical test has {count} possible underlying conditions. "
            f"Prior weights are {prior}, and the observed result has relative "
            f"likelihoods {likelihood}. Return the posterior probabilities as a "
            f"JSON list of {count} exact rationals in the listed condition order."
        )


def _fourier_function(terms: list[dict[str, Any]]) -> sp.Expr:
    x = sp.Symbol("x")
    expression: sp.Expr = sp.Integer(0)
    for term in terms:
        coefficient = int(term["coefficient"])
        if term["kind"] == "power":
            expression += coefficient * x ** int(term["exponent"])
        elif term["kind"] == "cos":
            expression += coefficient * sp.cos(int(term["mode"]) * x)
        elif term["kind"] == "sin":
            expression += coefficient * sp.sin(int(term["mode"]) * x)
        else:
            raise ValueError(f"unsupported Fourier term kind: {term['kind']}")
    return expression


def _power_fourier_contribution(
    exponent: int,
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Exact (-pi, pi) Fourier moments for one monomial."""

    a0 = sp.pi**exponent / (exponent + 1) if exponent % 2 == 0 else sp.Integer(0)
    if exponent % 2 == 0:
        cosine_moment = sp.Integer(0)
        for degree in range(2, exponent + 1, 2):
            previous = cosine_moment
            # I_n = -2*n*pi^(n-1) - n*(n-1)*I_(n-2), with I_0 = 0.
            cosine_moment = -2 * degree * sp.pi ** (degree - 1)
            if degree > 2:
                cosine_moment -= degree * (degree - 1) * previous
        a1 = cosine_moment / sp.pi
        b1 = sp.Integer(0)
    else:
        sine_moment = 2 * sp.pi
        for degree in range(3, exponent + 1, 2):
            previous = sine_moment
            # K_n = 2*pi^n - n*(n-1)*K_(n-2), with K_1 = 2*pi.
            sine_moment = 2 * sp.pi**degree - degree * (degree - 1) * previous
        a1 = sp.Integer(0)
        b1 = sine_moment / sp.pi
    return a0, a1, b1


def _exact_fourier_coefficients(
    terms: list[dict[str, Any]],
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    totals = [sp.Integer(0), sp.Integer(0), sp.Integer(0)]
    for term in terms:
        coefficient = int(term["coefficient"])
        if term["kind"] == "power":
            contribution = _power_fourier_contribution(int(term["exponent"]))
        elif term["kind"] == "cos":
            mode = int(term["mode"])
            contribution = (
                sp.Integer(0),
                sp.Integer(int(mode == 1)),
                sp.Integer(0),
            )
        else:
            mode = int(term["mode"])
            contribution = (
                sp.Integer(0),
                sp.Integer(0),
                sp.Integer(int(mode == 1)),
            )
        for index in range(3):
            totals[index] += coefficient * contribution[index]
    return totals[0], totals[1], totals[2]


@register_generator
class FourierLinearGenerator:
    generator_id = "msc26_42_fourier_linear_v1"
    verifier_id = "msc26_42_fourier_linear_verifier_v1"
    msc_codes = ("26A42", "42A16")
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
        degree = min(1 + (difficulty - 1) // 3, 4)
        bound = 2 + difficulty // 2
        coefficients = [rng.randint(-bound, bound) for _ in range(degree)]
        leading = 0
        while leading == 0:
            leading = rng.randint(-bound, bound)
        coefficients.append(leading)
        terms: list[dict[str, Any]] = [
            {"kind": "power", "exponent": exponent, "coefficient": coefficient}
            for exponent, coefficient in enumerate(coefficients)
            if coefficient
        ]
        trig_count = 0 if difficulty < 7 else 1 + int(difficulty >= 10)
        for index in range(trig_count):
            kind = "cos" if (index + difficulty) % 2 == 0 else "sin"
            terms.append(
                {
                    "kind": kind,
                    "mode": rng.randint(1, 1 + difficulty // 5),
                    "coefficient": rng.choice(
                        [value for value in range(-bound, bound + 1) if value]
                    ),
                }
            )
        function = _fourier_function(terms)
        integrals = _exact_fourier_coefficients(terms)
        answer_values = {
            key: sp.sstr(sp.simplify(value))
            for key, value in zip(("a0", "a1", "b1"), integrals, strict=True)
        }
        term_contributions = []
        for term in terms:
            kind = str(term["kind"])
            coefficient = int(term["coefficient"])
            if kind == "power":
                index = int(term["exponent"])
                moment = _power_fourier_contribution(index)
            elif kind == "cos":
                index = int(term["mode"])
                moment = (sp.Integer(0), sp.Integer(int(index == 1)), sp.Integer(0))
            else:
                index = int(term["mode"])
                moment = (sp.Integer(0), sp.Integer(0), sp.Integer(int(index == 1)))
            term_contributions.append(
                {
                    "term": {
                        "kind": kind,
                        "index": index,
                        "coefficient": coefficient,
                    },
                    "moment": [sp.sstr(sp.simplify(value)) for value in moment],
                    "contribution": [sp.sstr(sp.simplify(coefficient * value)) for value in moment],
                }
            )
        steps = (
            step_text("fourier_term_moments", terms=term_contributions),
            step_text("fourier_linear_combination", **answer_values),
        )
        spec = {
            "spec_version": 1,
            "task_type": "fourier_series",
            "inputs": {
                "terms": terms,
                "interval": ["-pi", "pi"],
                "convention": "a0 + a1*cos(x) + b1*sin(x)",
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["a0", "a1", "b1"],
                "elements": "exact_constant",
            },
        }
        answer = json.dumps(answer_values, sort_keys=True, separators=(",", ":"))
        structure_key = (
            f"fourier_series:function={canonical_sympy_structure(function)}:terms={terms}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        expression = sp.sstr(_fourier_function(spec["inputs"]["terms"]))
        return (
            f"For f(x) = {expression} on [-pi, pi], find the Fourier "
            "coefficients a0, a1, and b1 using the convention "
            "f(x) ~ a0 + a1*cos(x) + b1*sin(x). Return a JSON object with "
            "keys a0, a1, b1 and exact constant values."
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
        expression = sp.sstr(_fourier_function(spec["inputs"]["terms"]))
        return (
            "A periodic signal on [-pi, pi] is "
            f"f(x) = {expression}. Using the series convention "
            "a0 + a1*cos(x) + b1*sin(x), return a JSON object with keys "
            "a0, a1, b1 and exact constant values."
        )
