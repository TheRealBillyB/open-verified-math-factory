from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

# Practical generator maxima at difficulty 10: hypergeometric parameters 55;
# distribution trials/counts and negative-binomial successes 25. These bounds
# keep exact probabilities readable while leaving ample structure capacity.
MAX_HYPERGEOMETRIC_PARAMETER = 100
MAX_BINOMIAL_TRIALS = 25
MAX_BINOMIAL_COUNT = 25
MAX_GEOMETRIC_COUNT = 25
MAX_NEGATIVE_BINOMIAL_SUCCESSES = 25
MAX_NEGATIVE_BINOMIAL_COUNT = 25


@register_verifier
class HypergeometricBayesVerifier(L3SpecVerifierBase):
    verifier_id = "msc60_hypergeometric_bayes_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "hypergeometric_bayes":
            raise CandidateParseError("unexpected task_type for probability verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        population = inputs.get("population")
        successes = inputs.get("successes")
        draws = inputs.get("draws")
        observed = inputs.get("observed")
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (population, successes, draws, observed)
            )
            or population < 1
            or population > MAX_HYPERGEOMETRIC_PARAMETER
            or not 0 <= successes <= population
            or successes > MAX_HYPERGEOMETRIC_PARAMETER
            or not 0 <= draws <= population
            or draws > MAX_HYPERGEOMETRIC_PARAMETER
            or not 0 <= observed <= draws
            or observed > MAX_HYPERGEOMETRIC_PARAMETER
        ):
            raise CandidateParseError("invalid hypergeometric inputs")
        prior = fraction_value(inputs.get("prior"), label="prior")
        likelihood_h = fraction_value(
            inputs.get("likelihood_h"),
            label="likelihood_h",
        )
        likelihood_not = fraction_value(
            inputs.get("likelihood_not_h"),
            label="likelihood_not_h",
        )
        if not 0 < prior < 1:
            raise CandidateParseError("prior must be strictly between 0 and 1")
        if not 0 <= likelihood_h <= 1 or not 0 <= likelihood_not <= 1:
            raise CandidateParseError("likelihoods must be between 0 and 1")
        if observed <= successes and draws - observed <= population - successes:
            hypergeometric = Fraction(
                math.comb(successes, observed)
                * math.comb(population - successes, draws - observed),
                math.comb(population, draws),
            )
        else:
            hypergeometric = Fraction(0)
        expected = Fraction(draws * successes, population)
        numerator = prior * likelihood_h * likelihood_h
        denominator = numerator + (1 - prior) * likelihood_not * likelihood_not
        if denominator == 0:
            raise CandidateParseError("Bayes denominator is zero")
        posterior = numerator / denominator
        answer = {
            "hypergeometric": fraction_text(hypergeometric),
            "expected_successes": fraction_text(expected),
            "posterior": fraction_text(posterior),
        }
        steps = (
            step_text(
                "hypergeometric_probability",
                value=fraction_text(hypergeometric),
            ),
            step_text(
                "expected_successes",
                value=fraction_text(expected),
            ),
            step_text("bayes_posterior", value=fraction_text(posterior)),
        )
        return answer, steps


@register_verifier
class DiscreteDistributionVerifier(L3SpecVerifierBase):
    verifier_id = "msc60_discrete_distribution_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "discrete_distribution":
            raise CandidateParseError("unexpected task_type for distribution verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        mode = inputs.get("distribution")
        p = fraction_value(inputs.get("p"), label="p")
        if mode not in {"binomial", "geometric", "negative_binomial"} or not 0 < p < 1:
            raise CandidateParseError("invalid distribution inputs")
        if mode == "binomial":
            trials = inputs.get("trials")
            count = inputs.get("count")
            if (
                isinstance(trials, bool)
                or not isinstance(trials, int)
                or trials < 1
                or trials > MAX_BINOMIAL_TRIALS
                or isinstance(count, bool)
                or not isinstance(count, int)
                or not 0 <= count <= trials
                or count > MAX_BINOMIAL_COUNT
            ):
                raise CandidateParseError("invalid binomial parameters")
            probability = math.comb(trials, count) * p**count * (1 - p) ** (trials - count)
            mean = trials * p
            variance = trials * p * (1 - p)
        elif mode == "geometric":
            count = inputs.get("count")
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or not 1 <= count <= MAX_GEOMETRIC_COUNT
            ):
                raise CandidateParseError("invalid geometric parameters")
            probability = (1 - p) ** (count - 1) * p
            mean = 1 / p
            variance = (1 - p) / (p * p)
        else:
            successes = inputs.get("successes")
            count = inputs.get("count")
            if (
                isinstance(successes, bool)
                or not isinstance(successes, int)
                or successes < 1
                or successes > MAX_NEGATIVE_BINOMIAL_SUCCESSES
                or isinstance(count, bool)
                or not isinstance(count, int)
                or not successes <= count <= MAX_NEGATIVE_BINOMIAL_COUNT
            ):
                raise CandidateParseError("invalid negative-binomial parameters")
            probability = (
                math.comb(count - 1, successes - 1) * p**successes * (1 - p) ** (count - successes)
            )
            mean = successes / p
            variance = successes * (1 - p) / (p * p)
        answer = {
            "distribution": mode,
            "mean": fraction_text(mean),
            "variance": fraction_text(variance),
            "probability": fraction_text(probability),
        }
        steps = (
            step_text(
                "distribution_parameters",
                value=dict(inputs),
            ),
            step_text("mean", value=fraction_text(mean)),
            step_text("variance", value=fraction_text(variance)),
            step_text("probability", value=fraction_text(probability)),
        )
        return answer, steps
