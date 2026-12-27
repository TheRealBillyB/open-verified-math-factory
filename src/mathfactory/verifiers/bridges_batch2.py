from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase


def _fraction(value: object) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError("boolean is not an exact rational")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise CandidateParseError("invalid rational value") from exc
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
        self.require_no_steps(steps)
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

        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("controllability_matrix_built", "rank_verified"),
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


@register_verifier
class BayesianPosteriorVerifier(SpecVerifierBase):
    verifier_id = "msc60_62_bayes_posterior_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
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

        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("posterior_normalized", "bayes_rule_satisfied"),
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
        self.require_no_steps(steps)
        a, b = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"a0", "a1", "b1"}:
            raise CandidateParseError("candidate must contain a0, a1, and b1")
        a0_candidate = _fraction(candidate["a0"])
        a1_candidate = _fraction(candidate["a1"])
        b1_candidate = _fraction(candidate["b1"])

        x = sp.Symbol("x")
        function = a + b * x
        a0 = sp.integrate(function, (x, -sp.pi, sp.pi)) / (2 * sp.pi)
        a1 = sp.integrate(function * sp.cos(x), (x, -sp.pi, sp.pi)) / sp.pi
        b1 = sp.integrate(function * sp.sin(x), (x, -sp.pi, sp.pi)) / sp.pi
        if a0_candidate != _to_fraction(a0):
            raise CandidateParseError("a0 does not match the exact Fourier integral")
        if a1_candidate != _to_fraction(a1):
            raise CandidateParseError("a1 does not match the exact Fourier integral")
        if b1_candidate != _to_fraction(b1):
            raise CandidateParseError("b1 does not match the exact Fourier integral")

        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("fourier_integrals_verified",),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "fourier_linear":
            raise CandidateParseError("unexpected task_type for Fourier verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        a = inputs.get("a")
        b = inputs.get("b")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (a, b)):
            raise CandidateParseError("a and b must be integers")
        return a, b


def _to_fraction(value: sp.Expr) -> Fraction:
    value = sp.simplify(value)
    if value.is_Integer:
        return Fraction(int(value))
    if value.is_Rational:
        return Fraction(int(value.p), int(value.q))
    raise CandidateParseError("Fourier coefficient is not rational")
