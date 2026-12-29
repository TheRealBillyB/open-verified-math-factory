from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value


def _sqrt_fraction(value: Fraction) -> Fraction:
    numerator = math.isqrt(value.numerator)
    denominator = math.isqrt(value.denominator)
    if numerator * numerator != value.numerator or denominator * denominator != value.denominator:
        raise CandidateParseError("expected an exact rational square")
    return Fraction(numerator, denominator)


@register_verifier
class KeplerOrbitVerifier(L3SpecVerifierBase):
    verifier_id = "msc85_kepler_orbit_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "kepler_orbits":
            raise CandidateParseError("unexpected task_type for astronomy verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        raw_mus = inputs.get("gravitational_parameters")
        raw_orbits = inputs.get("orbits")
        if (
            not isinstance(raw_mus, list)
            or not isinstance(raw_orbits, list)
            or not 2 <= len(raw_orbits) <= 5
            or len(raw_mus) != len(raw_orbits)
        ):
            raise CandidateParseError("invalid Kepler-orbit inputs")
        orbit_data = []
        for raw_mu, raw_orbit in zip(raw_mus, raw_orbits, strict=True):
            mu = fraction_value(raw_mu, label="gravitational_parameter")
            if mu <= 0 or not isinstance(raw_orbit, list) or len(raw_orbit) != 4:
                raise CandidateParseError("invalid orbit state")
            rx, ry, vx, vy = (fraction_value(value, label="state component") for value in raw_orbit)
            radius_squared = rx * rx + ry * ry
            if radius_squared <= 0:
                raise CandidateParseError("orbit position must be nonzero")
            radius = _sqrt_fraction(radius_squared)
            energy = (vx * vx + vy * vy) / 2 - mu / radius
            if energy >= 0:
                raise CandidateParseError("orbit must be a bound ellipse")
            angular_momentum = rx * vy - ry * vx
            ev_x = vy * angular_momentum / mu - rx / radius
            ev_y = -vx * angular_momentum / mu - ry / radius
            eccentricity = _sqrt_fraction(ev_x * ev_x + ev_y * ev_y)
            if not 0 <= eccentricity < 1:
                raise CandidateParseError("orbit is not elliptic")
            semi_major = -mu / (2 * energy)
            orbit_data.append(
                {
                    "mu": mu,
                    "energy": energy,
                    "angular_momentum": angular_momentum,
                    "eccentricity_vector": [ev_x, ev_y],
                    "eccentricity": eccentricity,
                    "semi_major_axis": semi_major,
                    "periapsis": semi_major * (1 - eccentricity),
                    "apoapsis": semi_major * (1 + eccentricity),
                }
            )
        base_axis = orbit_data[0]["semi_major_axis"]
        base_mu = orbit_data[0]["mu"]
        period_ratios = [
            (data["semi_major_axis"] / base_axis) ** 3 * (base_mu / data["mu"])
            for data in orbit_data
        ]
        answer_orbits = []
        steps = []
        for index, data in enumerate(orbit_data):
            answer_orbit = {
                "energy": fraction_text(data["energy"]),
                "angular_momentum": fraction_text(data["angular_momentum"]),
                "eccentricity_vector": [
                    fraction_text(data["eccentricity_vector"][0]),
                    fraction_text(data["eccentricity_vector"][1]),
                ],
                "eccentricity": fraction_text(data["eccentricity"]),
                "semi_major_axis": fraction_text(data["semi_major_axis"]),
                "periapsis": fraction_text(data["periapsis"]),
                "apoapsis": fraction_text(data["apoapsis"]),
            }
            answer_orbits.append(answer_orbit)
            steps.append(step_text("orbital_elements", orbit=index, value=answer_orbit))
        period_ratio_values = [fraction_text(value) for value in period_ratios]
        answer = {
            "orbits": answer_orbits,
            "period_ratios_squared": period_ratio_values,
        }
        steps.append(step_text("period_ratios_squared", value=period_ratio_values))
        return answer, tuple(steps)
