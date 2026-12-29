from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_TRIPLES = (
    (3, 4, 5),
    (5, 12, 13),
    (8, 15, 17),
    (7, 24, 25),
    (20, 21, 29),
    (9, 40, 41),
    (12, 35, 37),
    (11, 60, 61),
)


def _sqrt_fraction(value: Fraction) -> Fraction:
    import math

    numerator = math.isqrt(value.numerator)
    denominator = math.isqrt(value.denominator)
    if numerator * numerator != value.numerator or denominator * denominator != value.denominator:
        raise ValueError("expected an exact rational square")
    return Fraction(numerator, denominator)


def _random_fraction(rng: random.Random, bound: int) -> Fraction:
    return Fraction(rng.randint(1, bound), rng.randint(1, bound))


def _make_orbit(rng: random.Random, difficulty: int) -> tuple[Fraction, list[Fraction]]:
    bound = 3 + difficulty
    first, second, hypotenuse = rng.choice(_TRIPLES)
    cos = Fraction(rng.choice([-1, 1]) * first, hypotenuse)
    sin = Fraction(rng.choice([-1, 1]) * second, hypotenuse)
    while True:
        eccentricity = Fraction(
            rng.randint(1, bound),
            rng.randint(2, bound + 1),
        )
        if eccentricity < 1:
            break
    p_root = _random_fraction(rng, bound)
    mu_root = _random_fraction(rng, bound)
    p = p_root * p_root
    mu = mu_root * mu_root
    radius = p / (1 + eccentricity * cos)
    rx, ry = radius * cos, radius * sin
    scale = mu_root / p_root
    vx = scale * (-sin)
    vy = scale * (eccentricity + cos)
    return mu, [rx, ry, vx, vy]


@register_generator
class KeplerOrbitGenerator(L3SpecGenerator):
    generator_id = "msc85_kepler_orbit_v1"
    verifier_id = "msc85_kepler_orbit_verifier_v1"
    msc_codes = ("85A04", "85A15")
    msc_primary = "85"
    branch_name = "astronomy_astrophysics"
    framing_type = "symbolic"
    structure_family = "msc85_kepler_orbit_family"
    seed_scope = "msc85_kepler_orbit_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        orbit_count = 2 + difficulty // 5
        mus = []
        orbits = []
        orbit_data = []
        for _ in range(orbit_count):
            mu, orbit = _make_orbit(rng, difficulty)
            mus.append(fraction_text(mu))
            orbits.append([fraction_text(value) for value in orbit])
            rx, ry, vx, vy = orbit
            radius = _sqrt_fraction(rx * rx + ry * ry)
            speed_squared = vx * vx + vy * vy
            energy = speed_squared / 2 - mu / radius
            angular_momentum = rx * vy - ry * vx
            ev_x = vy * angular_momentum / mu - rx / radius
            ev_y = -vx * angular_momentum / mu - ry / radius
            eccentricity = _sqrt_fraction(ev_x * ev_x + ev_y * ev_y)
            semi_major = -mu / (2 * energy)
            periapsis = semi_major * (1 - eccentricity)
            apoapsis = semi_major * (1 + eccentricity)
            orbit_data.append(
                {
                    "mu": mu,
                    "energy": energy,
                    "angular_momentum": angular_momentum,
                    "eccentricity_vector": [ev_x, ev_y],
                    "eccentricity": eccentricity,
                    "semi_major_axis": semi_major,
                    "periapsis": periapsis,
                    "apoapsis": apoapsis,
                }
            )
        base_axis = orbit_data[0]["semi_major_axis"]
        base_mu = orbit_data[0]["mu"]
        period_ratios = [
            (data["semi_major_axis"] / base_axis) ** 3 * (base_mu / data["mu"])
            for data in orbit_data
        ]
        spec = {
            "spec_version": 1,
            "task_type": "kepler_orbits",
            "inputs": {
                "gravitational_parameters": mus,
                "orbits": orbits,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["orbits", "period_ratios_squared"],
            },
        }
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
        answer = {
            "orbits": answer_orbits,
            "period_ratios_squared": [fraction_text(value) for value in period_ratios],
        }
        steps.append(
            step_text(
                "period_ratios_squared",
                value=[fraction_text(value) for value in period_ratios],
            )
        )
        answer_text = json_answer(answer)
        structure_key = f"kepler:mus={tuple(mus)}:orbits={tuple(tuple(orbit) for orbit in orbits)}"
        return spec, answer_text, tuple(steps), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "Dimensionless planar Keplerian two-body orbits use gravitational "
            f"parameters mu = {values['gravitational_parameters']} for orbits "
            f"with state vectors [r_x,r_y,v_x,v_y] = {values['orbits']}. For "
            "each orbit define r = sqrt(r_x^2+r_y^2), h = r_x*v_y-r_y*v_x, "
            "energy epsilon = (v_x^2+v_y^2)/2 - mu/r, eccentricity vector "
            "e_vec = (v_y*h/mu-r_x/r, -v_x*h/mu-r_y/r), e = |e_vec|, "
            "semi-major axis a = -mu/(2*epsilon), periapsis a(1-e), and "
            "apoapsis a(1+e). All generated orbits are ellipses with 0<e<1. "
            "Also compute the squared Kepler period ratios "
            "(a_i/a_0)^3*(mu_0/mu_i) for each orbit relative to orbit 0. "
            "Return a JSON object with keys "
            "orbits (a list in input order of objects with keys energy, "
            "angular_momentum, eccentricity_vector, eccentricity, "
            "semi_major_axis, periapsis, apoapsis) and "
            "period_ratios_squared (a list in input order). Use exact "
            "rational strings."
        )


@register_generator
class KeplerOrbitWordProblemGenerator(KeplerOrbitGenerator):
    generator_id = "msc85_kepler_orbit_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A dimensionless Newtonian two-body calculation uses "
            f"gravitational parameters {values['gravitational_parameters']} "
            "and planar state vectors "
            f"[r_x,r_y,v_x,v_y] = {values['orbits']}. For each orbit compute "
            "specific energy (v^2)/2-mu/r, signed angular momentum "
            "h=r_x*v_y-r_y*v_x, eccentricity vector "
            "(v_y*h/mu-r_x/r, -v_x*h/mu-r_y/r), eccentricity, semi-major "
            "axis -mu/(2*epsilon), periapsis, and apoapsis. All are bound "
            "ellipses. Return JSON with keys orbits (objects with energy, "
            "angular_momentum, eccentricity_vector, eccentricity, "
            "semi_major_axis, periapsis, apoapsis in input order) and "
            "period_ratios_squared = (a_i/a_0)^3*(mu_0/mu_i) in input order. Use exact "
            "rational strings."
        )
