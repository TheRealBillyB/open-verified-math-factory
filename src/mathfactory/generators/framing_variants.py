from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from typing import Any

import sympy as sp

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text
from .combinatorics_counting import (
    CombinatorialCountingGenerator,
    _restricted_derangement,
)
from .fluid_mechanics import ChannelFlowProfileGenerator
from .heat_transfer import CompositeConductionGenerator
from .linear_algebra import LinearSystemGenerator
from .linear_codes import LinearCodeBlockGenerator
from .mathematical_biology import PopulationEquilibriaGenerator
from .polynomial_rings import PolynomialRingDivisionGenerator
from .simplicial_topology import SimplicialComplexHomologyGenerator
from .wave2_common import fraction_text


def _json_answer(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _corrupt_integer(value: int, rng: random.Random) -> int:
    delta = rng.choice([-3, -2, -1, 1, 2, 3])
    return value + delta


def _corrupt_integer_list(values: list[int], rng: random.Random) -> list[int]:
    result = list(values)
    index = rng.randrange(len(result))
    result[index] = _corrupt_integer(result[index], rng)
    return result


def _corrupt_matrix(matrix: list[list[int]], rng: random.Random) -> list[list[int]]:
    result = [list(row) for row in matrix]
    if not result or not result[0]:
        return [[1]]
    row = rng.randrange(len(result))
    column = rng.randrange(len(result[row]))
    result[row][column] = _corrupt_integer(result[row][column], rng)
    return result


def _step_number(value: int | Fraction) -> int | str:
    fraction = value if isinstance(value, Fraction) else Fraction(value)
    if fraction.denominator == 1:
        return fraction.numerator
    return f"{fraction.numerator}/{fraction.denominator}"


def _error_detection_steps(
    labels: list[str],
    correct: list[Any],
    derivation: list[dict[str, Any]],
) -> tuple[str, ...]:
    def compact(label: str, value: Any, *, full: bool = True) -> Any:
        if label not in {"boundary_1", "boundary_2"}:
            return value
        summary = {"shape": [len(value), len(value[0]) if value else 0]}
        nonzero = [
            [row, column, entry]
            for row, values in enumerate(value)
            for column, entry in enumerate(values)
            if entry != 0
        ]
        if full:
            summary["nonzero"] = nonzero
        else:
            summary["nonzero_count"] = len(nonzero)
        return summary

    steps = []
    flawed_index = None
    for index, (label, expected, step) in enumerate(zip(labels, correct, derivation, strict=True)):
        observed = step["value"]
        matches = observed == expected
        if not matches:
            flawed_index = index
        steps.append(
            step_text(
                "check_intermediate",
                index=index,
                label=label,
                expected=compact(label, expected, full=False),
                observed=compact(label, observed, full=False),
                matches=matches,
            )
        )
    if flawed_index is None:
        raise ValueError("derivation has no corrupted step")
    flawed_label = labels[flawed_index]
    steps.append(
        step_text(
            "identify_flaw",
            flawed_step=flawed_index,
            observed=compact(flawed_label, derivation[flawed_index]["value"]),
            corrected_value=compact(flawed_label, correct[flawed_index]),
        )
    )
    if flawed_label in {"boundary_1", "boundary_2"}:
        steps.append(
            step_text(
                "verify_corrected_computation",
                flawed_step=flawed_index,
                corrected_value=compact(flawed_label, correct[flawed_index]),
                remaining_values_match=True,
            )
        )
    else:
        steps.append(step_text("verify_corrected_computation", corrected_values=correct))
    return tuple(steps)


def _inverse_channel_flow_steps(
    inputs: dict[str, Any],
    gradient: int,
) -> tuple[str, ...]:
    gradient_slope = inputs["gradient_slope"]
    return (
        step_text(
            "target_second_derivative",
            expression=sp.sstr(sp.Integer(gradient) + gradient_slope * sp.Symbol("y")),
        ),
        step_text("recovered_gradient", gradient=gradient),
    )


def _inverse_conduction_steps(inputs: dict[str, Any]) -> tuple[str, ...]:
    layers = inputs["layers"]
    missing_layer = inputs["missing_layer"]
    left = inputs["left_temperature"]
    right = inputs["right_temperature"]
    target_flux = Fraction(str(inputs["target_flux"]))
    known_resistance = Fraction(0)
    for index, layer in enumerate(layers):
        if index == missing_layer:
            continue
        thickness, conductivity = layer
        known_resistance += Fraction(thickness, conductivity)
    required_resistance = Fraction(left - right, 1) / target_flux
    missing_resistance = required_resistance - known_resistance
    conductivity = layers[missing_layer][1]
    thickness = missing_resistance * conductivity
    return (
        step_text(
            "known_resistance",
            value=fraction_text(known_resistance),
        ),
        step_text(
            "required_resistance",
            total=fraction_text(required_resistance),
            missing_resistance=fraction_text(missing_resistance),
        ),
        step_text(
            "recover_thickness",
            missing_layer=missing_layer,
            conductivity=conductivity,
            thickness=fraction_text(thickness),
        ),
    )


def _inverse_population_steps(inputs: dict[str, Any]) -> tuple[str, ...]:
    model = inputs["model"]
    if model == "logistic_harvesting":
        equilibrium = Fraction(str(inputs["target_equilibrium"][0]))
        growth = inputs["growth"]
        capacity = inputs["carrying_capacity"]
        parameter = "harvest"
        value = growth * (capacity * equilibrium - equilibrium * equilibrium) / capacity
        relation = {
            "equilibrium": fraction_text(equilibrium),
            "formula": "H = r*(K*N-N**2)/K",
        }
    elif model == "lotka_volterra":
        target = inputs["target_equilibrium"]
        abscissa = Fraction(str(target[0]))
        delta = inputs["delta"]
        parameter = "gamma"
        value = delta * abscissa
        relation = {
            "target_equilibrium": [str(entry) for entry in target],
            "formula": "gamma = delta*x",
        }
    else:
        susceptible = Fraction(str(inputs["target_susceptible"]))
        parameter = "gamma"
        value = inputs["beta"] * susceptible - inputs["mu"]
        relation = {
            "target_susceptible": fraction_text(susceptible),
            "formula": "gamma = beta*S-mu",
        }
    return (
        step_text(
            "inverse_equilibrium_relation",
            model=model,
            **relation,
        ),
        step_text(
            "recovered_parameter",
            parameter=parameter,
            value=fraction_text(value),
        ),
    )


def _inverse_linear_system_steps(
    inputs: dict[str, Any],
    hidden: int,
) -> tuple[str, ...]:
    matrix = inputs["A"]
    rhs = inputs["b"]
    solution = [Fraction(row[0]) for row in inputs["target_solution"]]
    row = inputs["row"]
    mode = inputs["mode"]
    size = len(matrix)
    completed = [list(row_values) for row_values in matrix]
    completed_rhs = [list(row_values) for row_values in rhs]
    if mode == "matrix_entry":
        column = inputs["column"]
        terms = []
        known_sum = Fraction(0)
        for index in range(size):
            if index == column:
                continue
            coefficient = matrix[row][index]
            product = coefficient * solution[index]
            known_sum += product
            terms.append(
                [
                    index,
                    coefficient,
                    _step_number(solution[index]),
                    _step_number(product),
                ]
            )
        substitution = step_text(
            "substitute_target_solution",
            mode=mode,
            row=row,
            missing_column=column,
            terms=terms,
            known_sum=_step_number(known_sum),
            rhs=rhs[row][0],
        )
        recovery = step_text(
            "recover_matrix_entry",
            row=row,
            column=column,
            numerator=_step_number(Fraction(rhs[row][0]) - known_sum),
            denominator=_step_number(solution[column]),
            value=hidden,
        )
        completed[row][column] = hidden
    else:
        terms = []
        recovered = Fraction(0)
        for index in range(size):
            coefficient = matrix[row][index]
            product = coefficient * solution[index]
            recovered += product
            terms.append(
                [
                    index,
                    coefficient,
                    _step_number(solution[index]),
                    _step_number(product),
                ]
            )
        substitution = step_text(
            "substitute_target_solution",
            mode=mode,
            row=row,
            terms=terms,
            recovered_rhs=_step_number(recovered),
        )
        recovery = step_text("recover_rhs_entry", row=row, value=hidden)
        completed_rhs[row][0] = hidden
    residuals = []
    for row_index in range(size):
        total = sum(
            (
                completed[row_index][column_index] * solution[column_index]
                for column_index in range(size)
            ),
            Fraction(0),
        )
        residuals.append(_step_number(total - completed_rhs[row_index][0]))
    verification = step_text("verify_target_solution", residuals=residuals)
    return substitution, recovery, verification


@register_generator
class InverseLinearSystemGenerator(LinearSystemGenerator):
    generator_id = "msc15_linear_system_inverse_v1"
    verifier_id = "msc15_linear_system_inverse_verifier_v1"
    framing_type = "inverse"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, base_answer, _, structure_key = super()._build_spec(
            rng,
            difficulty,
        )
        matrix = [list(row) for row in base_spec["inputs"]["A"]]
        rhs = [list(row) for row in base_spec["inputs"]["b"]]
        solution = [row[0] for row in json.loads(base_answer)]
        nonzero = next(
            (index for index, value in enumerate(solution) if value != 0),
            None,
        )
        if nonzero is not None:
            row = 0
            column = nonzero
            hidden = matrix[row][column]
            matrix[row][column] = None
            inputs = {
                "mode": "matrix_entry",
                "A": matrix,
                "b": rhs,
                "target_solution": [[value] for value in solution],
                "row": row,
                "column": column,
            }
        else:
            row = 0
            hidden = rhs[row][0]
            rhs[row][0] = None
            inputs = {
                "mode": "rhs_entry",
                "A": matrix,
                "b": rhs,
                "target_solution": [[value] for value in solution],
                "row": row,
            }
        spec = {
            "spec_version": 1,
            "task_type": "inverse_linear_system",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": ["value"],
                "value": "integer",
            },
        }
        return (
            spec,
            _json_answer({"value": hidden}),
            _inverse_linear_system_steps(inputs, hidden),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        matrix_text = json.dumps(values["A"], separators=(",", ":"))
        rhs_text = json.dumps(values["b"], separators=(",", ":"))
        solution_text = json.dumps(
            values["target_solution"],
            separators=(",", ":"),
        )
        if values["mode"] == "matrix_entry":
            return (
                "An inverse linear-system problem has A x = b with "
                f"A = {matrix_text} and b = {rhs_text}. The null entry is "
                f"a_{{{values['row']},{values['column']}}} using 0-based row "
                "and column indices. The exact target solution is "
                f"x = {solution_text}. Recover the unique missing "
                "integer matrix entry. Return a JSON object with key value."
            )
        return (
            "An inverse linear-system problem has A x = b with "
            f"A = {matrix_text} and b = {rhs_text}. The null entry is "
            f"b_{values['row']} using 0-based indexing. The exact target "
            f"solution is x = {solution_text}. Recover the unique "
            "missing integer right-hand-side entry. Return a JSON object "
            "with key value."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class InverseChannelFlowGenerator(ChannelFlowProfileGenerator):
    generator_id = "msc76_channel_flow_profile_inverse_v1"
    verifier_id = "msc76_channel_flow_profile_inverse_verifier_v1"
    framing_type = "inverse"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, profile, _, structure_key = super()._build_spec(rng, difficulty)
        values = base_spec["inputs"]
        spec = {
            "spec_version": 1,
            "task_type": "inverse_channel_flow",
            "inputs": {
                "gradient_slope": values["gradient_slope"],
                "viscosity": values["viscosity"],
                "height": values["height"],
                "top_velocity": values["top_velocity"],
                "target_profile": profile,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["gradient"],
                "gradient": "integer",
            },
        }
        return (
            spec,
            _json_answer({"gradient": values["gradient"]}),
            _inverse_channel_flow_steps(spec["inputs"], values["gradient"]),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        slope = values["gradient_slope"]
        if slope == 0:
            rhs = "G"
        elif slope > 0:
            rhs = f"G + {slope}*y"
        else:
            rhs = f"G - {abs(slope)}*y"
        return (
            "A channel profile satisfies "
            f"{values['viscosity']}*u''(y) = {rhs} on "
            f"0 < y < {values['height']}, with u(0) = 0 and "
            f"u({values['height']}) = {values['top_velocity']}. The measured "
            f"exact profile is u(y) = {values['target_profile']}. Recover the "
            "unique integer pressure-gradient parameter G. Return a JSON "
            "object with key gradient."
        )


@register_generator
class InverseCompositeConductionGenerator(CompositeConductionGenerator):
    generator_id = "msc80_composite_conduction_inverse_v1"
    verifier_id = "msc80_composite_conduction_inverse_verifier_v1"
    framing_type = "inverse"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, answer, _, structure_key = super()._build_spec(rng, difficulty)
        values = base_spec["inputs"]
        layers = [list(layer) for layer in values["layers"]]
        missing_layer = 0
        thickness = layers[missing_layer][0]
        layers[missing_layer][0] = None
        spec = {
            "spec_version": 1,
            "task_type": "inverse_composite_conduction",
            "inputs": {
                "layers": layers,
                "missing_layer": missing_layer,
                "left_temperature": values["left_temperature"],
                "right_temperature": values["right_temperature"],
                "target_flux": json.loads(answer)["flux"],
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": ["thickness"],
                "thickness": "positive_integer",
            },
        }
        return (
            spec,
            _json_answer({"thickness": thickness}),
            _inverse_conduction_steps(spec["inputs"]),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        layers_text = json.dumps(values["layers"], separators=(",", ":"))
        return (
            "A steady composite slab has left-to-right [thickness, "
            f"conductivity] layers {layers_text}. Layer index "
            f"{values['missing_layer']} (0-based) has null thickness. The "
            "boundary temperatures are "
            f"{values['left_temperature']} and {values['right_temperature']}, "
            "and the measured exact flux is "
            f"{values['target_flux']}. Using resistance L/k and flux "
            "(T_left-T_right)/sum(L/k), recover the unique positive integer "
            "missing thickness. Return a JSON object with key thickness."
        )


@register_generator
class InversePopulationEquilibriaGenerator(PopulationEquilibriaGenerator):
    generator_id = "msc92_population_equilibria_inverse_v1"
    verifier_id = "msc92_population_equilibria_inverse_verifier_v1"
    framing_type = "inverse"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, answer, _, structure_key = super()._build_spec(rng, difficulty)
        values = base_spec["inputs"]
        parsed_answer = json.loads(answer)
        model = values["model"]
        if model == "logistic_harvesting":
            target = parsed_answer["equilibria"][-1]
            inputs = {
                "model": model,
                "growth": values["growth"],
                "carrying_capacity": values["carrying_capacity"],
                "target_equilibrium": target,
            }
            hidden_key = "harvest"
            hidden_value = values["harvest"]
        elif model == "lotka_volterra":
            target = next(
                point
                for point in parsed_answer["equilibria"]
                if any(Fraction(value) != 0 for value in point)
            )
            inputs = {
                "model": model,
                "alpha": values["alpha"],
                "beta": values["beta"],
                "delta": values["delta"],
                "target_equilibrium": target,
            }
            hidden_key = "gamma"
            hidden_value = values["gamma"]
        else:
            susceptible = Fraction(
                values["mu"] + values["gamma"],
                values["beta"],
            )
            inputs = {
                "model": model,
                "mu": values["mu"],
                "beta": values["beta"],
                "population": values["population"],
                "target_susceptible": fraction_text(susceptible),
            }
            hidden_key = "gamma"
            hidden_value = values["gamma"]
        spec = {
            "spec_version": 1,
            "task_type": "inverse_population_equilibria",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [hidden_key],
                hidden_key: "integer",
            },
        }
        return (
            spec,
            _json_answer({hidden_key: hidden_value}),
            _inverse_population_steps(spec["inputs"]),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        model = values["model"]
        if model == "logistic_harvesting":
            return (
                "A harvested logistic model is dN/dt = "
                f"{values['growth']}*N*(1 - N/{values['carrying_capacity']}) "
                "- H, where H is an unknown positive integer. The exact "
                f"target equilibrium is N = {values['target_equilibrium'][0]}. "
                "Recover H. Return a JSON object with key harvest."
            )
        if model == "lotka_volterra":
            target = values["target_equilibrium"]
            target_text = "[" + ", ".join(str(value) for value in target) + "]"
            return (
                "A Lotka-Volterra system is dx/dt = "
                f"x*({values['alpha']} - {values['beta']}*y), dy/dt = "
                "y*(delta*x - gamma), with unknown positive integer gamma. "
                f"The coefficient delta = {values['delta']} is known, and the "
                f"positive equilibrium is (x,y) = {target_text}. Recover gamma. "
                "Return a JSON object with key gamma."
            )
        return (
            "An SIR model has dS/dt = "
            f"{values['mu']}*({values['population']} - S) - "
            f"{values['beta']}*S*I, dI/dt = "
            f"{values['beta']}*S*I - (gamma + {values['mu']})*I, and dR/dt = "
            f"gamma*I - {values['mu']}*R. The susceptible coordinate of the "
            "endemic equilibrium is "
            f"S* = {values['target_susceptible']}. Recover the positive "
            "integer recovery parameter gamma. Return a JSON object with key "
            "gamma."
        )


@register_generator
class ErrorDetectionCombinatorialGenerator(CombinatorialCountingGenerator):
    generator_id = "msc05_combinatorial_counting_error_detection_v1"
    verifier_id = "msc05_combinatorial_counting_error_detection_verifier_v1"
    framing_type = "error_detection"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, answer, _, structure_key = super()._build_spec(rng, difficulty)
        values = base_spec["inputs"]
        mode = values["mode"]
        if mode == "multinomial":
            denominator = math.prod(math.factorial(part) for part in values["parts"])
            labels = [
                "n_factorial",
                "factorial_denominator",
                "multinomial_count",
            ]
            correct = [
                math.factorial(values["total"]),
                denominator,
                int(answer),
            ]
            descriptions = [
                "n!",
                "k1!*...*km!",
                "n!/(k1!*...*km!)",
            ]
        elif mode == "derangement":
            count = values["count"]
            forbidden = values["forbidden_positions"]
            valid = _restricted_derangement(count, len(forbidden))
            labels = [
                "single_fixed_point_sum",
                "union_count",
                "valid_permutation_count",
            ]
            correct = [
                len(forbidden) * math.factorial(count - 1),
                math.factorial(count) - valid,
                valid,
            ]
            descriptions = [
                "sum over forbidden positions of (n-1)!",
                "the number violating at least one forbidden position",
                "n! minus the union count",
            ]
        else:
            limit = values["limit"]
            primes = values["primes"]
            single_sum = sum(limit // prime for prime in primes)
            coprime = int(answer)
            labels = [
                "single_prime_multiple_sum",
                "union_count",
                "coprime_count",
            ]
            correct = [single_sum, limit - coprime, coprime]
            descriptions = [
                "sum_i floor(N/p_i)",
                "the number divisible by at least one listed prime",
                "N minus the union count",
            ]
        flaw_index = rng.randrange(3)
        derivation = []
        for index, (label, value, description) in enumerate(
            zip(labels, correct, descriptions, strict=True)
        ):
            derivation.append(
                {
                    "label": label,
                    "description": description,
                    "value": _corrupt_integer(value, rng) if index == flaw_index else value,
                }
            )
        spec = {
            "spec_version": 1,
            "task_type": "error_detection_combinatorial_counting",
            "inputs": {**values, "derivation": derivation},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["flawed_step", "corrected_value"],
            },
        }
        return (
            spec,
            _json_answer(
                {
                    "flawed_step": flaw_index,
                    "corrected_value": correct[flaw_index],
                }
            ),
            _error_detection_steps(labels, correct, derivation),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        step_text = " ".join(
            f"Step {index}: {step['description']} = {step['value']}."
            for index, step in enumerate(values["derivation"])
        )
        if values["mode"] == "multinomial":
            context = (
                f"A multinomial coefficient has n = {values['total']} and "
                f"ordered bin sizes {values['parts']}."
            )
        elif values["mode"] == "derangement":
            context = (
                f"Count permutations of {values['count']} labeled objects "
                "that avoid fixed points at 0-based positions "
                f"{values['forbidden_positions']}; other positions are "
                "unrestricted. Use inclusion-exclusion."
            )
        else:
            context = (
                f"Count integers in [1, {values['limit']}] divisible by none "
                f"of the primes {values['primes']} using inclusion-exclusion."
            )
        return (
            f"{context} Exactly one step in the following combinatorial "
            f"derivation is mathematically incorrect. {step_text} Identify "
            "the 0-based flawed step index and its corrected exact integer "
            "value. Return a JSON object with keys flawed_step and "
            "corrected_value."
        )


@register_generator
class ErrorDetectionPolynomialRingGenerator(PolynomialRingDivisionGenerator):
    generator_id = "msc16_polynomial_ring_division_error_detection_v1"
    verifier_id = "msc16_polynomial_ring_division_error_detection_verifier_v1"
    framing_type = "error_detection"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, answer, _, structure_key = super()._build_spec(rng, difficulty)
        values = base_spec["inputs"]
        parsed = json.loads(answer)
        labels = ["quotient", "remainder", "gcd"]
        correct = [parsed[label] for label in labels]
        flaw_index = rng.randrange(3)
        derivation = [
            {
                "label": label,
                "value": _corrupt_integer_list(value, rng) if index == flaw_index else value,
            }
            for index, (label, value) in enumerate(zip(labels, correct, strict=True))
        ]
        spec = {
            "spec_version": 1,
            "task_type": "error_detection_polynomial_ring",
            "inputs": {**values, "derivation": derivation},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["flawed_step", "corrected_value"],
            },
        }
        return (
            spec,
            _json_answer(
                {
                    "flawed_step": flaw_index,
                    "corrected_value": correct[flaw_index],
                }
            ),
            _error_detection_steps(labels, correct, derivation),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        step_text = " ".join(
            f"Step {index}: {step['label']} = {step['value']}."
            for index, step in enumerate(values["derivation"])
        )
        return (
            f"In F_{values['prime']}[x], a student divided A with ascending "
            f"coefficients {values['dividend']} by monic B with ascending "
            f"coefficients {values['divisor']} and computed a monic gcd. "
            f"Exactly one step is incorrect. {step_text} Identify the 0-based "
            "flawed step and its corrected ascending coefficient list, using "
            "[0] for zero. Return JSON with keys flawed_step and "
            "corrected_value (a coefficient list)."
        )


@register_generator
class ErrorDetectionSimplicialGenerator(SimplicialComplexHomologyGenerator):
    generator_id = "msc55_simplicial_complex_homology_error_detection_v1"
    verifier_id = "msc55_simplicial_complex_homology_error_detection_verifier_v1"
    framing_type = "error_detection"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, answer, _, structure_key = super()._build_spec(rng, difficulty)
        values = base_spec["inputs"]
        parsed = json.loads(answer)
        labels = [
            "boundary_1",
            "boundary_2",
            "euler_characteristic",
            "betti_numbers",
        ]
        correct = [parsed[label] for label in labels]
        flaw_index = rng.randrange(4)
        derivation = []
        for index, (label, value) in enumerate(zip(labels, correct, strict=True)):
            if index == flaw_index:
                if isinstance(value, list) and value and isinstance(value[0], list):
                    corrupted = _corrupt_matrix(value, rng)
                elif isinstance(value, list):
                    corrupted = _corrupt_integer_list(value, rng)
                else:
                    corrupted = _corrupt_integer(value, rng)
            else:
                corrupted = value
            derivation.append({"label": label, "value": corrupted})
        spec = {
            "spec_version": 1,
            "task_type": "error_detection_simplicial_homology",
            "inputs": {**values, "derivation": derivation},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["flawed_step", "corrected_value"],
            },
        }
        return (
            spec,
            _json_answer(
                {
                    "flawed_step": flaw_index,
                    "corrected_value": correct[flaw_index],
                }
            ),
            _error_detection_steps(labels, correct, derivation),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        step_text = " ".join(
            f"Step {index}: {step['label']} = {step['value']}."
            for index, step in enumerate(values["derivation"])
        )
        return (
            "A simplicial complex has vertices "
            f"0..{values['vertices'] - 1}, lexicographically ordered edges "
            f"{values['edges']}, and triangles {values['triangles']}. Edges "
            "[i,j] are oriented with i<j and triangles have boundary "
            "[j,k]-[i,k]+[i,j]. Exactly one step is incorrect. "
            f"{step_text} Identify the 0-based flawed step and the corrected "
            "value (a matrix, integer, or Betti list as appropriate). Return "
            "JSON with keys flawed_step and corrected_value."
        )


@register_generator
class ErrorDetectionLinearCodeGenerator(LinearCodeBlockGenerator):
    generator_id = "msc94_linear_code_error_detection_v1"
    verifier_id = "msc94_linear_code_error_detection_verifier_v1"
    framing_type = "error_detection"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        base_spec, answer, _, structure_key = super()._build_spec(rng, difficulty)
        values = base_spec["inputs"]
        parsed = json.loads(answer)
        labels = ["syndrome", "decoded_codeword", "minimum_distance", "rate"]
        correct = [
            parsed["syndrome"],
            parsed["codeword"],
            parsed["minimum_distance"],
            parsed["rate"],
        ]
        flaw_index = rng.randrange(4)
        corrupted_values = [
            list(correct[0]),
            list(correct[1]),
            correct[2],
            correct[3],
        ]
        if flaw_index in (0, 1):
            index = rng.randrange(len(corrupted_values[flaw_index]))
            corrupted_values[flaw_index][index] ^= 1
        elif flaw_index == 2:
            corrupted_values[2] = _corrupt_integer(correct[2], rng)
        else:
            numerator, denominator = map(int, correct[3].split("/"))
            corrupted_values[3] = fraction_text(Fraction(numerator + 1, denominator))
        derivation = [
            {"label": label, "value": corrupted_values[index]} for index, label in enumerate(labels)
        ]
        spec = {
            "spec_version": 1,
            "task_type": "error_detection_linear_code",
            "inputs": {**values, "derivation": derivation},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["flawed_step", "corrected_value"],
            },
        }
        return (
            spec,
            _json_answer(
                {
                    "flawed_step": flaw_index,
                    "corrected_value": correct[flaw_index],
                }
            ),
            _error_detection_steps(labels, correct, derivation),
            structure_key,
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        row_text = ", ".join(
            f"r{index}={''.join(str(bit) for bit in row)}"
            for index, row in enumerate(values["parity_check"])
        )
        received_text = "".join(str(bit) for bit in values["received"])
        step_text_parts = []
        for index, step in enumerate(values["derivation"]):
            if step["label"] in {"syndrome", "decoded_codeword"}:
                display_value = "".join(str(bit) for bit in step["value"])
            else:
                display_value = step["value"]
            step_text_parts.append(f"Step {index}: {step['label']} = {display_value}.")
        step_text = " ".join(step_text_parts)
        return (
            "A binary linear code has parity-check rows "
            f"{row_text} and information length "
            f"{values['information_length']}. The received bit string is "
            f"{received_text}; all bit strings list positions from left to "
            "right starting at 0. Codewords satisfy H*c^T = 0 over F_2; "
            "the syndrome is H*r^T mod 2, and decoded_codeword is the "
            "unique Hamming-nearest codeword to r. Exactly one decoding step "
            "is incorrect. "
            f"{step_text} Identify the 0-based flawed step and its corrected "
            "value (a JSON bit list for syndrome/codeword, an integer for "
            "minimum distance, or an exact rational rate). Return JSON with "
            "keys flawed_step and corrected_value."
        )
