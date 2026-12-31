from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


def _apply_boost(
    dt: Fraction,
    dx: Fraction,
    beta: Fraction,
    gamma: Fraction,
) -> tuple[Fraction, Fraction]:
    return gamma * (dt - beta * dx), gamma * (dx - beta * dt)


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


@register_verifier
class LorentzBoostVerifier(SpecVerifierBase):
    verifier_id = "msc83_lorentz_boost_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        beta, velocity, event, boost_count = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        required = {
            "gamma",
            "boosted_dt",
            "boosted_dx",
            "invariant",
            "added_velocity",
        }
        if not isinstance(candidate, dict) or set(candidate) != required:
            raise CandidateParseError("candidate is missing required fields")
        gamma = fraction_value(candidate["gamma"], label="gamma")
        boosted_dt = fraction_value(candidate["boosted_dt"], label="boosted_dt")
        boosted_dx = fraction_value(candidate["boosted_dx"], label="boosted_dx")
        invariant = fraction_value(candidate["invariant"], label="invariant")
        added_velocity = fraction_value(candidate["added_velocity"], label="added_velocity")
        p, q = beta
        radicand = q * q - p * p
        root = math.isqrt(radicand)
        if root * root != radicand or root == 0:
            raise CandidateParseError("beta does not have a rational Lorentz factor")
        v_num, v_den = velocity
        velocity_radicand = v_den * v_den - v_num * v_num
        velocity_root = math.isqrt(velocity_radicand)
        if velocity_root * velocity_root != velocity_radicand or velocity_root == 0:
            raise CandidateParseError("velocity does not have a rational Lorentz factor")
        expected_gamma = Fraction(q, root)
        velocity_gamma = Fraction(v_den, velocity_root)
        beta_value = Fraction(p, q)
        velocity_value = Fraction(v_num, v_den)
        dt, dx = event
        expected_dt = Fraction(dt)
        expected_dx = Fraction(dx)
        expected_added = Fraction(0)
        for index in range(boost_count):
            current_beta, current_gamma = (
                (beta_value, expected_gamma) if index % 2 == 0 else (velocity_value, velocity_gamma)
            )
            expected_dt, expected_dx = (
                current_gamma * (expected_dt - current_beta * expected_dx),
                current_gamma * (expected_dx - current_beta * expected_dt),
            )
            expected_added = (
                current_beta
                if index == 0
                else (expected_added + current_beta) / (1 + expected_added * current_beta)
            )
        expected_invariant = dt * dt - dx * dx
        if gamma != expected_gamma:
            raise CandidateParseError("incorrect Lorentz factor")
        if boosted_dt != expected_dt or boosted_dx != expected_dx:
            raise CandidateParseError("incorrect boosted coordinates")
        if invariant != expected_invariant:
            raise CandidateParseError("incorrect invariant interval")
        if added_velocity != expected_added:
            raise CandidateParseError("incorrect velocity addition")
        expected_steps = _lorentz_steps(
            beta_value,
            velocity_value,
            event,
            boost_count,
            expected_gamma,
            velocity_gamma,
        )
        level, step_checks = verify_optional_steps(steps, expected_steps)
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=(
                "lorentz_boost_verified",
                "invariant_and_velocity_addition_verified",
                *step_checks,
            ),
        )

    @staticmethod
    def _parse_spec(
        spec: Mapping[str, Any],
    ) -> tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        int,
    ]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "lorentz_boost":
            raise CandidateParseError("unexpected task_type for relativity verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        beta = inputs.get("beta")
        velocity = inputs.get("velocity")
        event = inputs.get("event")
        boost_count = inputs.get("boost_count")
        if (
            not isinstance(beta, list)
            or len(beta) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in beta)
            or not 0 < beta[0] < beta[1]
        ):
            raise CandidateParseError("beta must be a rational 0 < p/q < 1")
        if (
            not isinstance(velocity, list)
            or len(velocity) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in velocity)
            or not 0 < velocity[0] < velocity[1]
        ):
            raise CandidateParseError("velocity must be a rational 0 < r/s < 1")
        if (
            not isinstance(event, list)
            or len(event) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in event)
        ):
            raise CandidateParseError("event must contain integer dt and dx")
        if (
            isinstance(boost_count, bool)
            or not isinstance(boost_count, int)
            or not 1 <= boost_count <= 3
        ):
            raise CandidateParseError("boost_count must be 1, 2, or 3")
        return (
            (beta[0], beta[1]),
            (velocity[0], velocity[1]),
            (event[0], event[1]),
            boost_count,
        )
