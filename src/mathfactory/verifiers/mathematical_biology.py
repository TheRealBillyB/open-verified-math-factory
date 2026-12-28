from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_value


def _stability(value: Fraction) -> str:
    if value < 0:
        return "stable"
    if value > 0:
        return "unstable"
    return "neutral"


def _canonical_stability(label: str, model: str) -> str:
    if model == "lotka_volterra":
        if label in {"unstable", "unstable saddle"}:
            return "unstable"
        if label in {"neutral", "neutral center"}:
            return "neutral"
    if model == "sir" and label == "unstable saddle":
        return "unstable"
    return label


def _parse_point(value: object, dimension: int) -> tuple[Fraction, ...]:
    if not isinstance(value, list) or len(value) != dimension:
        raise CandidateParseError("equilibrium has incorrect dimension")
    return tuple(fraction_value(entry, label="coordinate") for entry in value)


@register_verifier
class PopulationEquilibriaVerifier(SpecVerifierBase):
    verifier_id = "msc92_population_equilibria_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        model, parameters = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "equilibria",
            "stability",
        }:
            raise CandidateParseError("candidate must contain equilibria and stability")
        raw_equilibria = candidate["equilibria"]
        stability = candidate["stability"]
        if not isinstance(raw_equilibria, list) or not isinstance(stability, list):
            raise CandidateParseError("equilibria and stability must be lists")

        if model == "logistic_harvesting":
            growth = parameters["growth"]
            capacity = parameters["carrying_capacity"]
            harvest = parameters["harvest"]
            dimension = 1
            discriminant = growth * growth * capacity * capacity - 4 * growth * harvest * capacity
            root = math.isqrt(discriminant)
            if root * root != discriminant:
                raise CandidateParseError("generated logistic equilibria are not rational")
            denominator = 2 * growth
            expected_points = sorted(
                (
                    (Fraction(growth * capacity - root, denominator),),
                    (Fraction(growth * capacity + root, denominator),),
                )
            )
            expected_stability = [
                _stability(growth * (capacity - 2 * point[0]) / capacity)
                for point in expected_points
            ]
        elif model == "lotka_volterra":
            alpha = parameters["alpha"]
            beta = parameters["beta"]
            gamma = parameters["gamma"]
            delta = parameters["delta"]
            dimension = 2
            positive = (Fraction(gamma, delta), Fraction(alpha, beta))
            expected_points = sorted(((Fraction(0), Fraction(0)), positive))
            expected_stability = [
                "unstable saddle" if point == (Fraction(0), Fraction(0)) else "neutral center"
                for point in expected_points
            ]
        else:
            mu = parameters["mu"]
            beta = parameters["beta"]
            gamma = parameters["gamma"]
            population = parameters["population"]
            dimension = 3
            transmission_sum = mu + gamma
            if beta * population == transmission_sum:
                raise CandidateParseError("critical SIR equilibrium is not supported")
            if beta * population < transmission_sum:
                expected_points = [(Fraction(population), Fraction(0), Fraction(0))]
                expected_stability = ["stable"]
            else:
                susceptible = Fraction(transmission_sum, beta)
                infectious = Fraction(
                    mu * (population - susceptible),
                    transmission_sum,
                )
                recovered = Fraction(
                    gamma * (population - susceptible),
                    transmission_sum,
                )
                endemic = (susceptible, infectious, recovered)
                disease_free = (Fraction(population), Fraction(0), Fraction(0))
                expected_points = sorted((endemic, disease_free))
                expected_stability = [
                    "stable" if point == endemic else "unstable" for point in expected_points
                ]

        equilibria = [_parse_point(point, dimension) for point in raw_equilibria]
        if len(equilibria) != len(stability) or any(
            not isinstance(value, str) for value in stability
        ):
            raise CandidateParseError("stability must match the equilibrium list")
        if equilibria != expected_points:
            raise CandidateParseError("incorrect equilibria")
        if [_canonical_stability(value, model) for value in stability] != [
            _canonical_stability(value, model) for value in expected_stability
        ]:
            raise CandidateParseError("incorrect stability classification")
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("equilibria_verified", "jacobian_stability_verified"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[str, dict[str, int]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "population_equilibria":
            raise CandidateParseError("unexpected task_type for biology verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        model = inputs.get("model")
        if model == "logistic_harvesting":
            keys = ("growth", "carrying_capacity", "harvest")
        elif model == "lotka_volterra":
            keys = ("alpha", "beta", "gamma", "delta")
        elif model == "sir":
            keys = ("mu", "beta", "gamma", "population")
        else:
            raise CandidateParseError("unsupported population model")
        parameters = {}
        for key in keys:
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 1_000_000:
                raise CandidateParseError(f"{key} must be a positive integer")
            parameters[key] = value
        return model, parameters
