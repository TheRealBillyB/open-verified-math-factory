from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    parse_json_answer,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import parse_bounded_fraction


def _fraction(value: object) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError("boolean is not an exact rational")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is None:
            raise CandidateParseError("invalid rational value")
        return parsed
    raise CandidateParseError("expected an exact rational")


@register_verifier
class ControllabilityVerifier(SpecVerifierBase):
    verifier_id = "msc15_93_controllability_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        matrix, input_vector = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "controllable",
            "rank",
        }:
            raise CandidateParseError("candidate must contain controllable and rank")
        if not isinstance(candidate["controllable"], bool):
            raise CandidateParseError("controllable must be boolean")
        if isinstance(candidate["rank"], bool) or not isinstance(candidate["rank"], int):
            raise CandidateParseError("rank must be an integer")

        n = matrix.rows
        columns = [input_vector]
        for _ in range(1, n):
            columns.append(matrix * columns[-1])
        controllability_matrix = columns[0]
        for column in columns[1:]:
            controllability_matrix = controllability_matrix.row_join(column)
        rank = controllability_matrix.rank()
        if candidate["rank"] != rank:
            raise CandidateParseError("candidate rank does not match the controllability rank")
        if candidate["controllable"] != (rank == n):
            raise CandidateParseError("candidate controllability flag is incorrect")

        matrix_values = [[int(value) for value in row] for row in controllability_matrix.tolist()]
        gramian = controllability_matrix * controllability_matrix.T
        gramian_values = [[int(value) for value in row] for row in gramian.tolist()]
        expected_steps = (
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
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("controllability_matrix_built", "rank_verified", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[sp.Matrix, sp.Matrix]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "controllability":
            raise CandidateParseError("unexpected task_type for controllability verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_a = inputs.get("A")
        raw_b = inputs.get("B")
        if not isinstance(raw_a, list) or not 1 <= len(raw_a) <= 4:
            raise CandidateParseError("A must be a non-empty square matrix")
        n = len(raw_a)
        if any(not isinstance(row, list) or len(row) != n for row in raw_a):
            raise CandidateParseError("A must be square")
        if any(
            isinstance(value, bool) or not isinstance(value, int) for row in raw_a for value in row
        ):
            raise CandidateParseError("A must contain integers")
        if (
            not isinstance(raw_b, list)
            or len(raw_b) != n
            or any(isinstance(value, bool) or not isinstance(value, int) for value in raw_b)
        ):
            raise CandidateParseError("B must contain n integers")
        return sp.Matrix(raw_a), sp.Matrix(raw_b)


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


@register_verifier
class BayesianPosteriorVerifier(SpecVerifierBase):
    verifier_id = "msc60_62_bayes_posterior_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        prior, likelihood = self._parse_spec(spec)
        raw_posterior = parse_json_answer(candidate_answer)
        if not isinstance(raw_posterior, list) or len(raw_posterior) != len(prior):
            raise CandidateParseError("posterior must have one entry per hypothesis")
        posterior = [_fraction(value) for value in raw_posterior]
        if any(value < 0 for value in posterior):
            raise CandidateParseError("posterior probabilities must be non-negative")
        if sum(posterior) != 1:
            raise CandidateParseError("posterior probabilities must sum to 1")

        weights = [
            prior_value * likelihood_value
            for prior_value, likelihood_value in zip(prior, likelihood, strict=True)
        ]
        total = sum(weights)
        for index, value in enumerate(posterior):
            if value * total != weights[index]:
                raise CandidateParseError("posterior does not satisfy Bayes' rule")
        level, step_checks = verify_optional_steps(steps, _bayes_steps(prior, likelihood))
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("posterior_normalized", "bayes_rule_satisfied", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[list[int], list[int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "bayes_posterior":
            raise CandidateParseError("unexpected task_type for Bayes verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        prior = inputs.get("prior_weights")
        likelihood = inputs.get("relative_likelihoods")
        if not isinstance(prior, list) or not isinstance(likelihood, list):
            raise CandidateParseError("prior and likelihood must be lists")
        if not 1 <= len(prior) <= 10 or len(prior) != len(likelihood):
            raise CandidateParseError("prior and likelihood must have equal length 1..10")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in [*prior, *likelihood]
        ):
            raise CandidateParseError("prior and likelihood entries must be positive integers")
        return list(prior), list(likelihood)


@register_verifier
class FourierLinearVerifier(SpecVerifierBase):
    verifier_id = "msc26_42_fourier_linear_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        terms = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"a0", "a1", "b1"}:
            raise CandidateParseError("candidate must contain a0, a1, and b1")
        candidates = {key: _constant_expression(candidate[key]) for key in ("a0", "a1", "b1")}

        expected = {"a0": sp.Integer(0), "a1": sp.Integer(0), "b1": sp.Integer(0)}
        term_contributions = []
        for kind, index, coefficient in terms:
            moment = _exact_moment(kind, index)
            for key, value in zip(("a0", "a1", "b1"), moment, strict=True):
                expected[key] += coefficient * value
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
        for key, expected_value in expected.items():
            if sp.simplify(candidates[key] - expected_value) != 0:
                raise CandidateParseError(f"{key} does not match the exact Fourier integral")

        expected_steps = (
            step_text("fourier_term_moments", terms=term_contributions),
            step_text(
                "fourier_linear_combination",
                **{key: sp.sstr(sp.simplify(value)) for key, value in expected.items()},
            ),
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("fourier_integrals_verified", "convention_enforced", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[tuple[str, int, int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")

        # Backward compatibility for the original linear-only Batch 2 spec.
        if spec.get("task_type") == "fourier_linear":
            a = inputs.get("a")
            b = inputs.get("b")
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
                raise CandidateParseError("a and b must be integers")
            return [("power", 0, a), ("power", 1, b)]

        if spec.get("task_type") != "fourier_series":
            raise CandidateParseError("unexpected task_type for Fourier verifier")
        terms = inputs.get("terms")
        if not isinstance(terms, list) or not 1 <= len(terms) <= 20:
            raise CandidateParseError("Fourier terms must be a list of length 1..20")
        parsed: list[tuple[str, int, int]] = []
        seen: set[tuple[object, ...]] = set()
        for term in terms:
            if not isinstance(term, Mapping):
                raise CandidateParseError("each Fourier term must be an object")
            kind = term.get("kind")
            coefficient = term.get("coefficient")
            if (
                isinstance(coefficient, bool)
                or not isinstance(coefficient, int)
                or not -100 <= coefficient <= 100
                or coefficient == 0
            ):
                raise CandidateParseError("Fourier coefficients must be nonzero integers")
            if kind == "power":
                exponent = term.get("exponent")
                if (
                    isinstance(exponent, bool)
                    or not isinstance(exponent, int)
                    or not 0 <= exponent <= 12
                ):
                    raise CandidateParseError("Fourier power exponent must be 0..12")
                identity = ("power", exponent)
                parsed.append(("power", exponent, coefficient))
            elif kind in {"cos", "sin"}:
                mode = term.get("mode")
                if isinstance(mode, bool) or not isinstance(mode, int) or not 1 <= mode <= 12:
                    raise CandidateParseError("Fourier trig mode must be 1..12")
                identity = (kind, mode)
                parsed.append((kind, mode, coefficient))
            else:
                raise CandidateParseError("unsupported Fourier term kind")
            if identity in seen:
                raise CandidateParseError("duplicate Fourier term")
            seen.add(identity)
        return parsed


def _exact_moment(kind: str, index: int) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Independent exact Fourier moments, derived from parity recurrences."""

    if kind == "cos":
        return (sp.Integer(0), sp.Integer(int(index == 1)), sp.Integer(0))
    if kind == "sin":
        return (sp.Integer(0), sp.Integer(0), sp.Integer(int(index == 1)))
    if kind != "power":
        raise CandidateParseError("unsupported Fourier term kind")

    exponent = index
    a0 = sp.pi**exponent / (exponent + 1) if exponent % 2 == 0 else sp.Integer(0)
    if exponent % 2 == 0:
        # I_n = integral of x^n*cos(x), obtained by integrating by parts twice.
        cosine_moment = sp.Integer(0)
        for degree in range(2, exponent + 1, 2):
            previous = cosine_moment
            cosine_moment = -2 * degree * sp.pi ** (degree - 1)
            if degree > 2:
                cosine_moment -= degree * (degree - 1) * previous
        return a0, cosine_moment / sp.pi, sp.Integer(0)

    # K_n = integral of x^n*sin(x), obtained by integrating by parts twice.
    sine_moment = 2 * sp.pi
    for degree in range(3, exponent + 1, 2):
        previous = sine_moment
        sine_moment = 2 * sp.pi**degree - degree * (degree - 1) * previous
    return a0, sp.Integer(0), sine_moment / sp.pi


def _constant_expression(value: object) -> sp.Expr:
    if isinstance(value, bool):
        raise CandidateParseError("boolean is not an exact constant")
    if isinstance(value, int):
        return sp.Integer(value)
    if not isinstance(value, str):
        raise CandidateParseError("expected an exact constant string")
    expression = parse_sympy_expression(value)
    if expression.free_symbols:
        raise CandidateParseError("Fourier coefficient must not contain variables")
    return expression
