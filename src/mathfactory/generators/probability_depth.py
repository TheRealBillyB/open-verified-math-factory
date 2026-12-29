from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text


def _random_probability(rng: random.Random, bound: int) -> Fraction:
    """Sample an exact probability in [0, 1] with a fixed denominator."""
    return Fraction(rng.randint(0, bound), bound)


@register_generator
class HypergeometricBayesGenerator(L3SpecGenerator):
    generator_id = "msc60_hypergeometric_bayes_v1"
    verifier_id = "msc60_hypergeometric_bayes_verifier_v1"
    msc_codes = ("60C05",)
    msc_primary = "60"
    branch_name = "probability_combinatorial"
    framing_type = "symbolic"
    structure_family = "msc60_hypergeometric_bayes_family"
    seed_scope = "msc60_hypergeometric_bayes_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        population = 5 + 5 * difficulty
        successes = rng.randint(0, population)
        draws = rng.randint(0, population)
        observed = rng.randint(0, draws)
        bound = 5 + 5 * difficulty
        prior = Fraction(rng.randint(1, bound - 1), bound)
        likelihood_h = _random_probability(rng, bound)
        likelihood_not = _random_probability(rng, bound)
        if likelihood_h == 0 and likelihood_not == 0:
            # Keep Bayes' denominator nonzero while preserving probability bounds.
            likelihood_not = Fraction(1, 1)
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
        posterior = numerator / denominator
        spec = {
            "spec_version": 1,
            "task_type": "hypergeometric_bayes",
            "inputs": {
                "population": population,
                "successes": successes,
                "draws": draws,
                "observed": observed,
                "prior": fraction_text(prior),
                "likelihood_h": fraction_text(likelihood_h),
                "likelihood_not_h": fraction_text(likelihood_not),
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "hypergeometric",
                    "expected_successes",
                    "posterior",
                ],
            },
        }
        answer = json_answer(
            {
                "hypergeometric": fraction_text(hypergeometric),
                "expected_successes": fraction_text(expected),
                "posterior": fraction_text(posterior),
            }
        )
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
        structure_key = (
            f"hypergeometric_bayes:N={population}:K={successes}"
            f":n={draws}:k={observed}:prior={fraction_text(prior)}"
            f":a={fraction_text(likelihood_h)}:b={fraction_text(likelihood_not)}"
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "An urn has N = "
            f"{values['population']} items, K = {values['successes']} marked "
            f"items, and n = {values['draws']} draws are made without "
            f"replacement. Compute P(X=k) for k = {values['observed']} using "
            "the hypergeometric distribution, and compute the expected "
            "number of marked draws n*K/N. Separately, a hypothesis H has "
            f"prior P(H) = {values['prior']}. Two independent pieces of "
            "evidence each have likelihood "
            f"P(E|H) = {values['likelihood_h']} under H and "
            f"P(E|not H) = {values['likelihood_not_h']} under not H. Compute "
            "the posterior P(H|E1,E2) by Bayes' rule. Return a JSON object "
            "with keys hypergeometric, expected_successes, and posterior, all "
            "exact rationals."
        )


@register_generator
class HypergeometricBayesWordProblemGenerator(HypergeometricBayesGenerator):
    generator_id = "msc60_hypergeometric_bayes_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A sampling problem has population N = "
            f"{values['population']}, K = {values['successes']} marked items, "
            f"n = {values['draws']} draws made without replacement, and "
            f"observed k = {values['observed']}. Find the hypergeometric "
            "probability and expected marked count. In a separate two-evidence "
            f"Bayes update, use prior P(H) = {values['prior']}. The two evidence "
            "pieces are conditionally independent given the hypothesis (under H "
            "and under not H), with likelihoods "
            f"P(E|H) = {values['likelihood_h']} under H and "
            f"P(E|not H) = {values['likelihood_not_h']} under not H, so "
            "P(E1,E2|H) = P(E|H)^2 and P(E1,E2|not H) = P(E|not H)^2. "
            "Return JSON with keys hypergeometric, expected_successes, and "
            "posterior as exact rationals."
        )


@register_generator
class DiscreteDistributionGenerator(L3SpecGenerator):
    generator_id = "msc60_discrete_distribution_v1"
    verifier_id = "msc60_discrete_distribution_verifier_v1"
    msc_codes = ("60E05",)
    msc_primary = "60"
    branch_name = "probability_distributions"
    framing_type = "symbolic"
    structure_family = "msc60_discrete_distribution_family"
    seed_scope = "msc60_discrete_distribution_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        mode = ("binomial", "geometric", "negative_binomial")[(difficulty // 3) % 3]
        probability_denominator = 50 + 5 * difficulty
        denominator = rng.randint(2, probability_denominator)
        p = Fraction(rng.randint(1, denominator - 1), denominator)
        count_bound = 20 + difficulty // 2
        parameters = {"distribution": mode, "p": fraction_text(p)}
        if mode == "binomial":
            trials = rng.randint(1, count_bound)
            count = rng.randint(0, trials)
            probability = math.comb(trials, count) * p**count * (1 - p) ** (trials - count)
            mean = trials * p
            variance = trials * p * (1 - p)
            parameters.update({"trials": trials, "count": count})
        elif mode == "geometric":
            count = rng.randint(1, count_bound)
            probability = (1 - p) ** (count - 1) * p
            mean = 1 / p
            variance = (1 - p) / (p * p)
            parameters["count"] = count
        else:
            successes = rng.randint(1, count_bound)
            count = rng.randint(successes, count_bound)
            probability = (
                math.comb(count - 1, successes - 1) * p**successes * (1 - p) ** (count - successes)
            )
            mean = successes / p
            variance = successes * (1 - p) / (p * p)
            parameters.update({"successes": successes, "count": count})
        answer = {
            "distribution": mode,
            "mean": fraction_text(mean),
            "variance": fraction_text(variance),
            "probability": fraction_text(probability),
        }
        spec = {
            "spec_version": 1,
            "task_type": "discrete_distribution",
            "inputs": parameters,
            "answer_schema": {
                "kind": "json_object",
                "fields": ["distribution", "mean", "variance", "probability"],
            },
        }
        answer_text = json_answer(answer)
        steps = (
            step_text("distribution_parameters", value=parameters),
            step_text("mean", value=fraction_text(mean)),
            step_text("variance", value=fraction_text(variance)),
            step_text("probability", value=fraction_text(probability)),
        )
        structure_key = f"discrete_distribution:parameters={tuple(sorted(parameters.items()))}"
        return spec, answer_text, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["distribution"]
        if mode == "binomial":
            question = (
                f"For X~Binomial(n={values['trials']}, p={values['p']}), "
                f"compute P(X={values['count']}), E[X], and Var(X)."
            )
        elif mode == "geometric":
            question = (
                f"For a geometric(p={values['p']}) random variable supported "
                f"on k=1,2,..., compute P(X={values['count']}), E[X], and "
                "Var(X)."
            )
        else:
            question = (
                f"For a negative-binomial(r={values['successes']}, "
                f"p={values['p']}) random variable counting trials through "
                f"the r-th success, compute P(X={values['count']}), E[X], "
                "and Var(X)."
            )
        return (
            f"{question} Use exact rational arithmetic and return a JSON "
            "object with keys distribution, mean, variance, and probability."
        )


@register_generator
class DiscreteDistributionWordProblemGenerator(DiscreteDistributionGenerator):
    generator_id = "msc60_discrete_distribution_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        mode = values["distribution"]
        if mode == "binomial":
            question = (
                f"A binomial experiment has n={values['trials']} trials with "
                f"success probability {values['p']}. Find the probability "
                f"of {values['count']} successes, the mean, and the variance."
            )
        elif mode == "geometric":
            question = (
                f"A geometric experiment with success probability "
                f"{values['p']} stops at the first success. Find the "
                f"probability that the first success occurs on trial "
                f"{values['count']}, plus the mean and variance."
            )
        else:
            question = (
                f"A negative-binomial experiment with success probability "
                f"{values['p']} stops at success r={values['successes']}. "
                f"Find the probability that this occurs on trial "
                f"{values['count']}, plus the mean and variance."
            )
        return (
            f"{question} Return JSON with keys distribution, mean, variance, "
            "and probability, all exact rationals."
        )
