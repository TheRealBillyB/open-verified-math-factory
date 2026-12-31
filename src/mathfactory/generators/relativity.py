from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text


def _lorentz_steps(
    beta: Fraction,
    velocity: Fraction,
    event: tuple[int, int],
    boost_count: int,
    gamma: Fraction,
    velocity_gamma: Fraction,
) -> tuple[str, ...]:
    boosted_dt = Fraction(event[0])
    boosted_dx = Fraction(event[1])
    added_velocity = Fraction(0)
    rows = []
    for index in range(boost_count):
        current_beta, current_gamma = (
            (beta, gamma) if index % 2 == 0 else (velocity, velocity_gamma)
        )
        boosted_dt, boosted_dx = _apply_boost(
            boosted_dt,
            boosted_dx,
            current_beta,
            current_gamma,
        )
        added_velocity = (
            current_beta
            if index == 0
            else (added_velocity + current_beta) / (1 + added_velocity * current_beta)
        )
        rows.append(
            {
                "boost": index + 1,
                "beta": fraction_text(current_beta),
                "gamma": fraction_text(current_gamma),
                "dt": fraction_text(boosted_dt),
                "dx": fraction_text(boosted_dx),
                "added_velocity": fraction_text(added_velocity),
            }
        )
    return (
        step_text(
            "lorentz_factors",
            beta=fraction_text(beta),
            gamma=fraction_text(gamma),
            velocity=fraction_text(velocity),
            velocity_gamma=fraction_text(velocity_gamma),
        ),
        step_text("boost_sequence", boosts=rows),
        step_text(
            "invariant_interval",
            value=str(event[0] * event[0] - event[1] * event[1]),
        ),
    )


_TRIPLES = (
    (3, 4, 5),
    (5, 12, 13),
    (8, 15, 17),
    (7, 24, 25),
    (20, 21, 29),
    (9, 40, 41),
    (12, 35, 37),
    (11, 60, 61),
    (28, 45, 53),
    (33, 56, 65),
)


def _apply_boost(
    dt: Fraction,
    dx: Fraction,
    beta: Fraction,
    gamma: Fraction,
) -> tuple[Fraction, Fraction]:
    return gamma * (dt - beta * dx), gamma * (dx - beta * dt)


@register_generator
class LorentzBoostGenerator(L2SpecGenerator):
    generator_id = "msc83_lorentz_boost_v1"
    verifier_id = "msc83_lorentz_boost_verifier_v1"
    msc_codes = ("83A05",)
    msc_primary = "83"
    branch_name = "relativity_gravitation"
    framing_type = "symbolic"
    structure_family = "msc83_lorentz_boost_family"
    seed_scope = "msc83_lorentz_boost_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        scale = 1 + difficulty // 3
        leg, other, hyp = rng.choice(_TRIPLES)
        p, q = leg * scale, hyp * scale
        gamma_denominator = other * scale
        velocity_scale = 1 + difficulty // 4
        v_leg, v_other, v_hyp = rng.choice(_TRIPLES)
        v_num = v_leg * velocity_scale
        v_den = v_hyp * velocity_scale
        v_gamma_denominator = v_other * velocity_scale
        boost_count = 1 if difficulty <= 4 else 2 if difficulty <= 7 else 3
        bound = 2 + 2 * difficulty
        dt_int = rng.randint(-bound, bound)
        dx_int = rng.randint(-bound, bound)
        beta = Fraction(p, q)
        velocity = Fraction(v_num, v_den)
        gamma = Fraction(q, gamma_denominator)
        gamma_v = Fraction(v_den, v_gamma_denominator)
        dt = Fraction(dt_int)
        dx = Fraction(dx_int)
        boosted_dt, boosted_dx = dt, dx
        added_velocity = Fraction(0)
        for index in range(boost_count):
            current_beta, current_gamma = (beta, gamma) if index % 2 == 0 else (velocity, gamma_v)
            boosted_dt, boosted_dx = _apply_boost(
                boosted_dt,
                boosted_dx,
                current_beta,
                current_gamma,
            )
            added_velocity = (
                current_beta
                if index == 0
                else (added_velocity + current_beta) / (1 + added_velocity * current_beta)
            )
        spec = {
            "spec_version": 1,
            "task_type": "lorentz_boost",
            "inputs": {
                "beta": [p, q],
                "velocity": [v_num, v_den],
                "event": [dt_int, dx_int],
                "boost_count": boost_count,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "gamma",
                    "boosted_dt",
                    "boosted_dx",
                    "invariant",
                    "added_velocity",
                ],
            },
        }
        answer = json.dumps(
            {
                "gamma": fraction_text(gamma),
                "boosted_dt": fraction_text(boosted_dt),
                "boosted_dx": fraction_text(boosted_dx),
                "invariant": str(dt_int * dt_int - dx_int * dx_int),
                "added_velocity": fraction_text(added_velocity),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"lorentz_boost:beta={(p, q)}:velocity={(v_num, v_den)}"
            f":event={(dt_int, dx_int)}:count={boost_count}"
        )
        return (
            spec,
            answer,
            _lorentz_steps(beta, velocity, (dt_int, dx_int), boost_count, gamma, gamma_v),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        p, q = values["beta"]
        r, s = values["velocity"]
        dt, dx = values["event"]
        count = values["boost_count"]
        boost_descriptions = [
            f"beta = {p}/{q}" if index % 2 == 0 else f"v = {r}/{s}" for index in range(count)
        ]
        boost_text = ", then ".join(boost_descriptions)
        if count == 1:
            boost_clause = f"apply 1 collinear Lorentz boost along +x: {boost_text}"
        else:
            boost_clause = (
                f"apply {count} successive collinear Lorentz boosts along +x: {boost_text}"
            )
        return (
            "In units c = 1, "
            f"{boost_clause}. The initial event has "
            f"(dt, dx) = ({dt}, {dx}). Use gamma = 1/sqrt(1-beta**2) for the "
            "first boost, dt' = gamma*(dt-beta*dx), dx' = gamma*(dx-beta*dt), "
            "and invariant = dt**2-dx**2 for the original event. Return a JSON "
            "object with keys gamma (for beta), boosted_dt and boosted_dx "
            "after all boosts, invariant, and added_velocity (the relativistic "
            "sum of all applied velocities), all exact rationals."
        )


@register_generator
class LorentzBoostWordProblemGenerator(LorentzBoostGenerator):
    generator_id = "msc83_lorentz_boost_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        p, q = values["beta"]
        r, s = values["velocity"]
        dt, dx = values["event"]
        count = values["boost_count"]
        boost_descriptions = [
            f"beta = {p}/{q}" if index % 2 == 0 else f"v = {r}/{s}" for index in range(count)
        ]
        boost_text = ", then ".join(boost_descriptions)
        if count == 1:
            boost_clause = f"undergoes 1 collinear Lorentz boost along +x: {boost_text}"
        else:
            boost_clause = (
                f"undergoes {count} successive collinear Lorentz boosts along +x: {boost_text}"
            )
        return (
            "A dimensionless relativistic event with coordinate differences "
            f"(dt, dx) = ({dt}, {dx}) {boost_clause}. "
            "Using c = 1, find gamma for beta, the final boosted coordinate "
            "differences, the original invariant interval, and the total "
            "relativistic velocity sum. Return JSON with keys gamma, "
            "boosted_dt, boosted_dx, invariant, and added_velocity, all exact "
            "rationals."
        )
