from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_generator
from .batch4_common import step_text
from .wave2_common import L2SpecGenerator, fraction_text, polynomial_text

_ROTATIONS = (
    (3, 4, 5),
    (5, 12, 13),
    (8, 15, 17),
    (7, 24, 25),
    (20, 21, 29),
)


def _rotation_block(rng: random.Random) -> list[list[Fraction]]:
    a, b, c = rng.choice(_ROTATIONS)
    if rng.getrandbits(1):
        a, b = b, a
    if rng.getrandbits(1):
        b = -b
    return [[Fraction(a, c), Fraction(-b, c)], [Fraction(b, c), Fraction(a, c)]]


@register_generator
class QuantumMeasurementGenerator(L2SpecGenerator):
    generator_id = "msc15_81_quantum_measurement_v1"
    verifier_id = "msc15_81_quantum_measurement_verifier_v1"
    msc_codes = ("15A18", "81P15")
    msc_primary = "81"
    branch_name = "linear_algebra_quantum_bridge"
    framing_type = "symbolic"
    structure_family = "msc15_81_quantum_measurement_family"
    seed_scope = "msc15_81_quantum_measurement_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        size = 2 if difficulty <= 4 else 3 if difficulty <= 7 else 4
        bound = 1 + difficulty
        blocks = []
        remaining = size
        while remaining >= 2:
            blocks.append(_rotation_block(rng))
            remaining -= 2
        if remaining:
            blocks.append([[Fraction(1)]])
        q = sp.zeros(size)
        offset = 0
        for block in blocks:
            block_size = len(block)
            for row in range(block_size):
                for column in range(block_size):
                    q[offset + row, offset + column] = sp.Rational(
                        block[row][column].numerator,
                        block[row][column].denominator,
                    )
            offset += block_size
        eigenvalues = sorted(rng.sample(range(-bound, bound + 1), k=size))
        hamiltonian = q * sp.diag(*eigenvalues) * q.T
        state = [rng.randint(-bound, bound) for _ in range(size)]
        if not any(state):
            state[rng.randrange(size)] = 1
        basis = [[q[row, column] for column in range(size)] for row in range(size)]
        norm_squared = sum(value * value for value in state)
        probabilities = []
        for column in range(size):
            projection = sum(
                Fraction(q[row, column].p, q[row, column].q) * state[row] for row in range(size)
            )
            probabilities.append(projection * projection / norm_squared)
        expectation = sum(
            eigenvalue * probability
            for eigenvalue, probability in zip(eigenvalues, probabilities, strict=True)
        )
        spec = {
            "spec_version": 1,
            "task_type": "quantum_measurement",
            "inputs": {
                "hamiltonian": [
                    [fraction_text(Fraction(value.p, value.q)) for value in row]
                    for row in hamiltonian.tolist()
                ],
                "basis": [
                    [fraction_text(Fraction(value.p, value.q)) for value in row] for row in basis
                ],
                "state": state,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["eigenvalues", "probabilities", "expectation"],
            },
        }
        answer = json.dumps(
            {
                "eigenvalues": [str(value) for value in eigenvalues],
                "probabilities": [fraction_text(value) for value in probabilities],
                "expectation": fraction_text(expectation),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"quantum_measurement:H={tuple(tuple(row) for row in spec['inputs']['hamiltonian'])}"
            f":basis={tuple(tuple(vector) for vector in spec['inputs']['basis'])}"
            f":psi={tuple(state)}"
        )
        steps = (
            step_text(
                "spectral_data",
                eigenvalues=[str(value) for value in eigenvalues],
                state=state,
            ),
            step_text(
                "measurement_probabilities",
                probabilities=[fraction_text(value) for value in probabilities],
            ),
            step_text("expectation", expectation=fraction_text(expectation)),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A finite-dimensional quantum system has real symmetric Hamiltonian "
            f"H = {values['hamiltonian']}. The columns of "
            f"B = {values['basis']} form an orthonormal eigenbasis in the listed "
            "order, and the unnormalized state is "
            f"psi = {values['state']}. For each basis vector b_i, compute its "
            "eigenvalue lambda_i and measurement probability "
            "p_i = <b_i|psi>**2/<psi|psi>, then compute sum_i lambda_i*p_i. "
            "Return a JSON object with keys eigenvalues (list in basis order), "
            "probabilities (list of exact rationals in basis order), and "
            "expectation (exact rational)."
        )


@register_generator
class QuantumMeasurementWordProblemGenerator(QuantumMeasurementGenerator):
    generator_id = "msc15_81_quantum_measurement_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A quantum measurement is performed in the orthonormal eigenbasis "
            f"whose columns are {values['basis']}, with Hamiltonian "
            f"H = {values['hamiltonian']} and unnormalized state "
            f"psi = {values['state']}. Find each eigenvalue, each measurement "
            "probability <b_i|psi>**2/<psi|psi>, and the expected energy. "
            "Return JSON with keys eigenvalues (basis order), probabilities "
            "(exact rationals in basis order), and expectation (exact rational)."
        )


def _laplace_forcing(coefficients: list[int], b: int) -> sp.Expr:
    s = sp.Symbol("s")
    return sum(
        coefficient * sp.factorial(power) / (s - b) ** (power + 1)
        for power, coefficient in enumerate(coefficients)
    )


def _ode_solution(
    a: int,
    b: int,
    coefficients: list[int],
    y0: int,
) -> sp.Expr:
    t = sp.Symbol("t")
    if a + b != 0:
        q_coefficients = [sp.Rational(0) for _ in coefficients]
        for power in range(len(coefficients) - 1, -1, -1):
            higher = (power + 1) * q_coefficients[power + 1] if power + 1 < len(coefficients) else 0
            q_coefficients[power] = sp.Rational(
                coefficients[power] - higher,
                a + b,
            )
        particular = sum(
            coefficient * t**power for power, coefficient in enumerate(q_coefficients)
        ) * sp.exp(b * t)
    else:
        particular = sum(
            sp.Rational(coefficient, power + 1) * t ** (power + 1)
            for power, coefficient in enumerate(coefficients)
        ) * sp.exp(-a * t)
    constant = y0 - particular.subs(t, 0)
    return sp.expand(particular + constant * sp.exp(-a * t))


@register_generator
class LaplaceODEBridgeGenerator(L2SpecGenerator):
    generator_id = "msc34_44_laplace_ode_v1"
    verifier_id = "msc34_44_laplace_ode_verifier_v1"
    msc_codes = ("34A30", "44A10")
    msc_primary = "44"
    branch_name = "ode_laplace_bridge"
    framing_type = "symbolic"
    structure_family = "msc34_44_laplace_ode_family"
    seed_scope = "msc34_44_laplace_ode_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        a = rng.choice([value for value in range(-4, 5) if value])
        b = rng.choice([value for value in range(-4, 5) if value])
        length = 1 + difficulty // 4
        bound = 1 + difficulty
        coefficients = [rng.randint(-bound, bound) for _ in range(length - 1)]
        leading = rng.choice([value for value in range(-bound, bound + 1) if value])
        coefficients.append(leading)
        y0 = rng.randint(-bound, bound)
        s = sp.Symbol("s")
        forcing_transform = _laplace_forcing(coefficients, b)
        laplace = sp.cancel((forcing_transform + y0) / (s + a))
        solution = _ode_solution(a, b, coefficients, y0)
        spec = {
            "spec_version": 1,
            "task_type": "laplace_ode",
            "inputs": {
                "a": a,
                "b": b,
                "forcing": coefficients,
                "y0": y0,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["laplace", "solution"],
            },
        }
        answer = json.dumps(
            {"laplace": sp.sstr(laplace), "solution": sp.sstr(solution)},
            sort_keys=True,
            separators=(",", ":"),
        )
        steps = (
            step_text(
                "transfer_function",
                forcing_transform=sp.sstr(forcing_transform),
                numerator=sp.sstr(forcing_transform + y0),
                denominator=sp.sstr(s + a),
                laplace=sp.sstr(laplace),
            ),
            step_text(
                "initial_conditions",
                y0=y0,
                solution=sp.sstr(solution),
            ),
        )
        structure_key = f"laplace_ode:a={a}:b={b}:forcing={tuple(coefficients)}:y0={y0}"
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        polynomial = polynomial_text(values["forcing"], "t")
        return (
            f"Solve y'(t) + ({values['a']})*y(t) = ({polynomial})*exp({values['b']}*t) "
            f"with y(0) = {values['y0']} using Laplace transforms. Return a "
            "JSON object with keys laplace (Y(s) in the Laplace variable s) "
            "and solution (y(t) in t), both exact expressions."
        )


@register_generator
class LaplaceODEBridgeWordProblemGenerator(LaplaceODEBridgeGenerator):
    generator_id = "msc34_44_laplace_ode_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        polynomial = polynomial_text(values["forcing"], "t")
        return (
            "A forced linear ODE is "
            f"y'(t) + ({values['a']})*y(t) = ({polynomial})*exp({values['b']}*t) "
            f"with y(0) = {values['y0']}. Use the Laplace transform convention "
            "F(s) = integral_0^oo exp(-s*t) f(t) dt to find Y(s), and also "
            "find y(t). Return JSON with keys laplace (exact expression in s) "
            "and solution (exact expression in t)."
        )


def _temperature_coefficients(
    viscosity: int,
    conductivity: int,
    height: int,
    gradient: int,
    gradient_slope: int,
    top_velocity: int,
    cold: int,
    hot: int,
) -> list[Fraction]:
    y = sp.Symbol("y")
    a2 = Fraction(gradient, 2 * viscosity)
    a3 = Fraction(gradient_slope, 6 * viscosity)
    a1 = Fraction(top_velocity, height) - a2 * height - a3 * height**2
    velocity = a1 * y + a2 * y**2 + a3 * y**3
    dissipation = sp.expand(viscosity * sp.diff(velocity, y) ** 2)
    particular = -sp.Rational(1, conductivity) * sp.integrate(
        sp.integrate(dissipation, y),
        y,
    )
    constant = (Fraction(hot - cold) - Fraction(particular.subs(y, height))) / height
    temperature = sp.expand(particular + constant * y + cold)
    polynomial = sp.Poly(temperature, y)
    return [
        Fraction(
            int(sp.Rational(polynomial.coeff_monomial(y**power)).p),
            int(sp.Rational(polynomial.coeff_monomial(y**power)).q),
        )
        for power in range(polynomial.degree() + 1)
    ]


def _coefficient_form(prefix: str, degree: int) -> str:
    terms = []
    for power in range(degree + 1):
        name = f"{prefix}{power}"
        if power == 1:
            terms.append(f"{name}*y")
        elif power > 1:
            terms.append(f"{name}*y**{power}")
        else:
            terms.append(name)
    return " + ".join(terms)


@register_generator
class ChannelHeatCoefficientsGenerator(L2SpecGenerator):
    generator_id = "msc15_76_80_channel_heat_coefficients_v1"
    verifier_id = "msc15_76_80_channel_heat_coefficients_verifier_v1"
    msc_codes = ("15A06", "76D05", "80A20")
    msc_primary = "80"
    branch_name = "linear_algebra_fluid_heat_bridge"
    framing_type = "symbolic"
    structure_family = "msc15_76_80_channel_heat_coefficients_family"
    seed_scope = "msc15_76_80_channel_heat_coefficients_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        bound = 2 + difficulty
        height = rng.randint(1, bound)
        viscosity = rng.randint(1, bound)
        conductivity = rng.randint(1, bound)
        gradient = rng.choice([value for value in range(-bound, bound + 1) if value])
        top_velocity = 0 if difficulty <= 4 else rng.randint(-bound, bound)
        gradient_slope = (
            0
            if difficulty <= 7
            else rng.choice([value for value in range(-bound, bound + 1) if value])
        )
        cold = rng.randint(-bound, bound)
        hot = rng.randint(-bound, bound)
        a2 = Fraction(gradient, 2 * viscosity)
        a1 = (
            Fraction(top_velocity, height)
            - a2 * height
            - Fraction(gradient_slope, 6 * viscosity) * height**2
        )
        velocity = [Fraction(0), a1, a2]
        if gradient_slope:
            velocity.append(Fraction(gradient_slope, 6 * viscosity))
        temperature = _temperature_coefficients(
            viscosity,
            conductivity,
            height,
            gradient,
            gradient_slope,
            top_velocity,
            cold,
            hot,
        )
        spec = {
            "spec_version": 1,
            "task_type": "channel_heat_coefficients",
            "inputs": {
                "height": height,
                "viscosity": viscosity,
                "conductivity": conductivity,
                "gradient": gradient,
                "gradient_slope": gradient_slope,
                "top_velocity": top_velocity,
                "cold": cold,
                "hot": hot,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["velocity_coefficients", "temperature_coefficients"],
            },
        }
        answer = json.dumps(
            {
                "velocity_coefficients": [fraction_text(value) for value in velocity],
                "temperature_coefficients": [fraction_text(value) for value in temperature],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = (
            f"channel_heat:H={height}:mu={viscosity}:k={conductivity}"
            f":G={gradient}:G1={gradient_slope}:U={top_velocity}:T={(cold, hot)}"
        )
        velocity_text = [fraction_text(value) for value in velocity]
        temperature_text = [fraction_text(value) for value in temperature]
        steps = (
            step_text("velocity_coefficients", coefficients=velocity_text),
            step_text("temperature_coefficients", coefficients=temperature_text),
            step_text(
                "boundary_conditions",
                velocity_at_0="0",
                velocity_at_height=fraction_text(top_velocity),
                cold=fraction_text(cold),
                hot=fraction_text(hot),
            ),
        )
        return spec, answer, steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        velocity_degree = 3 if values["gradient_slope"] else 2
        temperature_degree = 2 * velocity_degree
        u_form = _coefficient_form("c", velocity_degree)
        t_form = _coefficient_form("d", temperature_degree)
        return (
            "A dimensionless channel has 0 <= y <= "
            f"{values['height']}, viscosity {values['viscosity']}, thermal "
            f"conductivity {values['conductivity']}, pressure-gradient "
            f"coefficients G0 = {values['gradient']} and G1 = "
            f"{values['gradient_slope']}, upper-plate speed "
            f"{values['top_velocity']}, T(0) = {values['cold']}, and "
            f"T(H) = {values['hot']}. The profile satisfies "
            "mu*u'' = G0 + G1*y with u(0)=0 and u(H)=U, and the "
            "viscous-dissipation temperature satisfies "
            "k*T'' + mu*(u')**2 = 0. Write "
            f"u(y) = {u_form} and T(y) = {t_form}. Return a JSON object with "
            "keys velocity_coefficients=[c0,c1,...] and "
            "temperature_coefficients=[d0,d1,...], all exact rationals in "
            "ascending degree order."
        )


@register_generator
class ChannelHeatCoefficientsWordProblemGenerator(ChannelHeatCoefficientsGenerator):
    generator_id = "msc15_76_80_channel_heat_coefficients_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        velocity_degree = 3 if values["gradient_slope"] else 2
        temperature_degree = 2 * velocity_degree
        u_form = _coefficient_form("c", velocity_degree)
        t_form = _coefficient_form("d", temperature_degree)
        return (
            "A dimensionless coupled fluid/heat channel has height "
            f"{values['height']}, viscosity {values['viscosity']}, thermal "
            f"conductivity {values['conductivity']}, pressure-gradient "
            f"coefficients G0 = {values['gradient']} and G1 = "
            f"{values['gradient_slope']}, upper-plate speed "
            f"{values['top_velocity']}, and boundary temperatures "
            f"T(0) = {values['cold']}, T(H) = {values['hot']}. Solve "
            "mu*u'' = G0 + G1*y with u(0)=0, u(H)=U and "
            "k*T'' + mu*(u')**2 = 0 with those temperatures. Using "
            f"u = {u_form} and T = {t_form}, return JSON with keys "
            "velocity_coefficients=[c0,c1,...] and "
            "temperature_coefficients=[d0,d1,...], all exact rationals in "
            "ascending degree order."
        )
