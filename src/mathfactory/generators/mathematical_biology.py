from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def _population_steps(
    model: str,
    inputs: dict[str, int],
    points: list[tuple[Fraction, ...]],
    stability: list[str],
) -> tuple[str, ...]:
    if model == "logistic_harvesting":
        growth = inputs["growth"]
        capacity = inputs["carrying_capacity"]
        harvest = inputs["harvest"]
        discriminant = growth * growth * capacity * capacity - 4 * growth * harvest * capacity
        details = {"discriminant": discriminant}
        jacobian = []
        for point, label in zip(points, stability, strict=True):
            derivative = growth * (capacity - 2 * point[0]) / capacity
            jacobian.append(
                {
                    "point": _point_text(point),
                    "derivative": fraction_text(derivative),
                    "stability": label,
                }
            )
    elif model == "lotka_volterra":
        alpha = inputs["alpha"]
        beta = inputs["beta"]
        gamma = inputs["gamma"]
        delta = inputs["delta"]
        details = {
            "positive_equilibrium": [
                fraction_text(Fraction(gamma, delta)),
                fraction_text(Fraction(alpha, beta)),
            ]
        }
        jacobian = []
        for point, label in zip(points, stability, strict=True):
            at_origin = point == (Fraction(0), Fraction(0))
            jacobian.append(
                {
                    "point": _point_text(point),
                    "trace": alpha - gamma if at_origin else 0,
                    "determinant": -alpha * gamma if at_origin else alpha * gamma,
                    "stability": label,
                }
            )
    else:
        mu = inputs["mu"]
        beta = inputs["beta"]
        gamma = inputs["gamma"]
        population = inputs["population"]
        transmission_sum = mu + gamma
        details = {
            "transmission_sum": transmission_sum,
            "beta_population": beta * population,
            "endemic_susceptible": fraction_text(Fraction(transmission_sum, beta)),
        }
        threshold = beta * population - transmission_sum
        jacobian = [
            {
                "point": _point_text(point),
                "threshold": threshold,
                "stability": label,
            }
            for point, label in zip(points, stability, strict=True)
        ]
    return (
        step_text(
            "equilibrium_solve",
            model=model,
            details=details,
            equilibria=[_point_text(point) for point in points],
        ),
        step_text("jacobian_stability", entries=jacobian),
    )


def _logistic_stability(r: int, K: int, equilibrium: Fraction) -> str:
    derivative = r * (K - 2 * equilibrium) / K
    if derivative < 0:
        return "stable"
    if derivative > 0:
        return "unstable"
    return "neutral"


def _point_text(point: tuple[Fraction, ...]) -> list[str]:
    return [fraction_text(value) for value in point]


@register_generator
class PopulationEquilibriaGenerator(L2SpecGenerator):
    generator_id = "msc92_population_equilibria_v1"
    verifier_id = "msc92_population_equilibria_verifier_v1"
    msc_codes = ("92D25", "92D30")
    msc_primary = "92"
    branch_name = "mathematical_biology"
    framing_type = "symbolic"
    structure_family = "msc92_population_equilibria_family"
    seed_scope = "msc92_population_equilibria_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        if difficulty <= 3:
            model = "logistic_harvesting"
            bound = 5 + 5 * difficulty
            first = rng.randint(1, bound)
            second = rng.choice([value for value in range(1, bound + 1) if value != first])
            carrying_capacity = first + second
            divisor = math.gcd(carrying_capacity, first * second)
            growth = carrying_capacity // divisor * rng.randint(1, bound)
            harvest = first * second // divisor * (growth // (carrying_capacity // divisor))
            roots = tuple(sorted((Fraction(first), Fraction(second))))
            stability = [_logistic_stability(growth, carrying_capacity, value) for value in roots]
            points = [(value,) for value in roots]
            inputs = {
                "model": model,
                "growth": growth,
                "carrying_capacity": carrying_capacity,
                "harvest": harvest,
            }
        elif difficulty <= 6:
            model = "lotka_volterra"
            coordinate_bound = 4 + 2 * difficulty
            alpha = rng.randint(1, coordinate_bound)
            beta = rng.randint(1, coordinate_bound)
            gamma = rng.randint(1, coordinate_bound)
            delta = rng.randint(1, coordinate_bound)
            positive = (
                Fraction(gamma, delta),
                Fraction(alpha, beta),
            )
            points = sorted(((Fraction(0), Fraction(0)), positive))
            stability = (
                ["unstable saddle", "neutral center"]
                if points[0] == (Fraction(0), Fraction(0))
                else ["neutral center", "unstable saddle"]
            )
            inputs = {
                "model": model,
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
                "delta": delta,
            }
        else:
            model = "sir"
            parameter_bound = 20 + 5 * difficulty
            mu = rng.randint(1, parameter_bound)
            gamma = rng.randint(1, parameter_bound)
            transmission_sum = mu + gamma
            population_bound = 500 + 50 * difficulty
            susceptible = rng.choice(
                [value for value in range(1, population_bound) if transmission_sum % value == 0]
            )
            population = susceptible + rng.randint(1, population_bound)
            beta = transmission_sum // susceptible
            infectious = Fraction(
                mu * (population - susceptible),
                transmission_sum,
            )
            recovered = Fraction(
                gamma * (population - susceptible),
                transmission_sum,
            )
            sir_points = [
                (Fraction(susceptible), infectious, recovered),
                (Fraction(population), Fraction(0), Fraction(0)),
            ]
            points = sorted(sir_points)
            stability_by_point = {
                sir_points[0]: "stable",
                sir_points[1]: "unstable",
            }
            stability = [stability_by_point[point] for point in points]
            inputs = {
                "model": model,
                "mu": mu,
                "beta": beta,
                "gamma": gamma,
                "population": population,
            }
        spec = {
            "spec_version": 1,
            "task_type": "population_equilibria",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": ["equilibria", "stability"],
            },
        }
        answer = json.dumps(
            {
                "equilibria": [_point_text(point) for point in points],
                "stability": stability,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"population_equilibria:model={model}:inputs={tuple(sorted(inputs.items()))}"
        )
        return (
            spec,
            answer,
            _population_steps(model, inputs, points, stability),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        model = values["model"]
        if model == "logistic_harvesting":
            model_text = (
                "dN/dt = "
                f"{values['growth']}*N*(1 - N/{values['carrying_capacity']}) "
                f"- {values['harvest']}"
            )
            coordinate_text = "Each equilibrium is a one-element list [N]."
        elif model == "lotka_volterra":
            model_text = (
                f"dx/dt = x*({values['alpha']} - {values['beta']}*y), "
                f"dy/dt = y*({values['delta']}*x - {values['gamma']})"
            )
            coordinate_text = "Each equilibrium is an ordered pair [x, y]."
        else:
            model_text = (
                "dS/dt = "
                f"{values['mu']}*({values['population']} - S) - "
                f"{values['beta']}*S*I, dI/dt = "
                f"{values['beta']}*S*I - "
                f"({values['gamma']} + {values['mu']})*I, dR/dt = "
                f"{values['gamma']}*I - {values['mu']}*R"
            )
            coordinate_text = (
                "Each equilibrium is an ordered triple [S, I, R] with "
                "S + I + R = "
                f"{values['population']}."
            )
        return (
            f"A dimensionless population model is {model_text}. Find every "
            "non-negative equilibrium and classify its local stability using "
            "the Jacobian linearization. "
            f"{coordinate_text} Order equilibrium points lexicographically by "
            "their coordinates. Return a JSON object with keys equilibria (a "
            "list of points, each a list of exact rational strings) and "
            "stability (the matching list of 'stable', 'unstable', 'neutral', "
            "'unstable saddle', or 'neutral center' strings as appropriate)."
        )


@register_generator
class PopulationEquilibriaWordProblemGenerator(PopulationEquilibriaGenerator):
    generator_id = "msc92_population_equilibria_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        model = values["model"]
        if model == "logistic_harvesting":
            model_text = (
                "a harvested logistic population with dN/dt = "
                f"{values['growth']}*N*(1 - N/{values['carrying_capacity']}) "
                f"- {values['harvest']}"
            )
            coordinate_text = "Each equilibrium is [N]."
        elif model == "lotka_volterra":
            model_text = (
                "a two-species Lotka-Volterra system with dx/dt = "
                f"x*({values['alpha']} - {values['beta']}*y) and dy/dt = "
                f"y*({values['delta']}*x - {values['gamma']})"
            )
            coordinate_text = "Each equilibrium is an ordered pair [x, y]."
        else:
            model_text = (
                "a normalized SIR epidemic with dS/dt = "
                f"{values['mu']}*({values['population']} - S) - "
                f"{values['beta']}*S*I, dI/dt = "
                f"{values['beta']}*S*I - "
                f"({values['gamma']} + {values['mu']})*I, and dR/dt = "
                f"{values['gamma']}*I - {values['mu']}*R"
            )
            coordinate_text = (
                f"Each equilibrium is [S, I, R], with total population {values['population']}."
            )
        return (
            f"Consider {model_text}. Locate every non-negative equilibrium and "
            "classify its local Jacobian stability. "
            f"{coordinate_text} Order the points lexicographically and return "
            "JSON with keys equilibria (lists of exact rational strings) and "
            "stability (matching classification strings: stable, unstable, "
            "neutral, unstable saddle, or neutral center as appropriate)."
        )
