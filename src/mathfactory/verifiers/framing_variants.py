from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from ..registry import register_verifier
from ..verification import (
    CandidateParseError,
    parse_json_answer,
    parse_sympy_expression,
)
from .batch4_common import step_text, verify_optional_steps
from .combinatorics_counting import (
    CombinatorialCountingVerifier,
    _inclusion_exclusion_count,
    _restricted_derangement,
)
from .linear_codes import _analyze_linear_code_inputs
from .polynomial_rings import (
    PolynomialRingDivisionVerifier,
    _divmod_poly,
    _monic_gcd,
)
from .simplicial_topology import (
    _betti_numbers,
    _boundary_matrices,
)
from .simplicial_topology import _parse_inputs as _parse_simplicial_inputs
from .spec_base import SpecVerifierBase
from .wave2_common import fraction_text, fraction_value


def _inputs_for(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


def _integer(value: object, *, label: str, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if positive and value <= 0:
        raise CandidateParseError(f"{label} must be positive")
    return value


def _json_exact_equal(candidate: object, expected: object) -> bool:
    if isinstance(expected, bool):
        return type(candidate) is bool and candidate == expected
    if isinstance(expected, int):
        return type(candidate) is int and candidate == expected
    if isinstance(expected, str):
        return type(candidate) is str and candidate == expected
    if isinstance(expected, list):
        return (
            isinstance(candidate, list)
            and len(candidate) == len(expected)
            and all(
                _json_exact_equal(left, right)
                for left, right in zip(candidate, expected, strict=True)
            )
        )
    return False


def _step_number(value: int | Fraction) -> int | str:
    fraction = value if isinstance(value, Fraction) else Fraction(value)
    if fraction.denominator == 1:
        return fraction.numerator
    return f"{fraction.numerator}/{fraction.denominator}"


def _error_detection_steps(
    labels: list[str],
    expected_values: list[Any],
    derivation: list[Mapping[str, Any]],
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
    for index, (label, expected, step) in enumerate(
        zip(labels, expected_values, derivation, strict=True)
    ):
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
        raise CandidateParseError("derivation must contain exactly one flaw")
    flawed_label = labels[flawed_index]
    steps.append(
        step_text(
            "identify_flaw",
            flawed_step=flawed_index,
            observed=compact(flawed_label, derivation[flawed_index]["value"]),
            corrected_value=compact(flawed_label, expected_values[flawed_index]),
        )
    )
    if flawed_label in {"boundary_1", "boundary_2"}:
        steps.append(
            step_text(
                "verify_corrected_computation",
                flawed_step=flawed_index,
                corrected_value=compact(
                    flawed_label,
                    expected_values[flawed_index],
                ),
                remaining_values_match=True,
            )
        )
    else:
        steps.append(
            step_text(
                "verify_corrected_computation",
                corrected_values=expected_values,
            )
        )
    return tuple(steps)


def _inverse_channel_flow_steps(
    inputs: Mapping[str, Any],
    target: sp.Expr,
) -> tuple[str, ...]:
    gradient_slope = _integer(inputs.get("gradient_slope"), label="gradient_slope")
    viscosity = _integer(inputs.get("viscosity"), label="viscosity", positive=True)
    y = sp.Symbol("y")
    second_derivative = sp.expand(viscosity * sp.diff(target, y, 2))
    recovered = sp.simplify(second_derivative - gradient_slope * y)
    if not recovered.is_Integer:
        raise CandidateParseError("recovered gradient must be an integer")
    return (
        step_text(
            "target_second_derivative",
            expression=sp.sstr(second_derivative),
        ),
        step_text("recovered_gradient", gradient=int(recovered)),
    )


def _inverse_conduction_steps(inputs: Mapping[str, Any]) -> tuple[str, ...]:
    layers = inputs["layers"]
    missing_layer = _integer(inputs.get("missing_layer"), label="missing_layer")
    left = _integer(inputs.get("left_temperature"), label="left_temperature")
    right = _integer(inputs.get("right_temperature"), label="right_temperature")
    target_flux = fraction_value(inputs.get("target_flux"), label="target_flux")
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
            value=_step_number(known_resistance),
        ),
        step_text(
            "required_resistance",
            total=_step_number(required_resistance),
            missing_resistance=_step_number(missing_resistance),
        ),
        step_text(
            "recover_thickness",
            missing_layer=missing_layer,
            conductivity=conductivity,
            thickness=_step_number(thickness),
        ),
    )


def _inverse_population_steps(inputs: Mapping[str, Any]) -> tuple[str, ...]:
    model = inputs.get("model")
    if model == "logistic_harvesting":
        target = inputs.get("target_equilibrium")
        equilibrium = fraction_value(target[0], label="target equilibrium")
        growth = _integer(inputs.get("growth"), label="growth", positive=True)
        capacity = _integer(
            inputs.get("carrying_capacity"),
            label="carrying_capacity",
            positive=True,
        )
        parameter = "harvest"
        value = growth * (capacity * equilibrium - equilibrium * equilibrium) / capacity
        relation = {
            "equilibrium": _step_number(equilibrium),
            "formula": "H = r*(K*N-N**2)/K",
        }
    elif model == "lotka_volterra":
        target = inputs.get("target_equilibrium")
        abscissa = fraction_value(target[0], label="target equilibrium")
        delta = _integer(inputs.get("delta"), label="delta", positive=True)
        parameter = "gamma"
        value = delta * abscissa
        relation = {
            "target_equilibrium": [str(entry) for entry in target],
            "formula": "gamma = delta*x",
        }
    elif model == "sir":
        susceptible = fraction_value(
            inputs.get("target_susceptible"),
            label="target_susceptible",
        )
        parameter = "gamma"
        value = _integer(inputs.get("beta"), label="beta", positive=True) * susceptible - _integer(
            inputs.get("mu"), label="mu", positive=True
        )
        relation = {
            "target_susceptible": _step_number(susceptible),
            "formula": "gamma = beta*S-mu",
        }
    else:
        raise CandidateParseError("unsupported inverse population model")
    return (
        step_text(
            "inverse_equilibrium_relation",
            model=model,
            **relation,
        ),
        step_text(
            "recovered_parameter",
            parameter=parameter,
            value=_step_number(value),
        ),
    )


def _inverse_linear_system_steps(
    mode: str,
    matrix: list[list[int]],
    rhs: list[int],
    solution: list[Fraction],
    row: int,
    column: int | None,
    answer: int,
) -> tuple[str, ...]:
    size = len(matrix)
    if mode == "matrix_entry":
        if column is None:
            raise CandidateParseError("matrix-entry recovery requires a column")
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
            rhs=rhs[row],
        )
        recovery = step_text(
            "recover_matrix_entry",
            row=row,
            column=column,
            numerator=_step_number(Fraction(rhs[row]) - known_sum),
            denominator=_step_number(solution[column]),
            value=answer,
        )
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
        recovery = step_text("recover_rhs_entry", row=row, value=answer)
    residuals = []
    for row_index in range(size):
        total = sum(
            (
                matrix[row_index][column_index] * solution[column_index]
                for column_index in range(size)
            ),
            Fraction(0),
        )
        residuals.append(_step_number(total - rhs[row_index]))
    verification = step_text("verify_target_solution", residuals=residuals)
    return substitution, recovery, verification


@register_verifier
class InverseLinearSystemVerifier(SpecVerifierBase):
    verifier_id = "msc15_linear_system_inverse_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = _inputs_for(spec, "inverse_linear_system")
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"value"}:
            raise CandidateParseError("candidate must contain key value")
        answer = _integer(candidate["value"], label="value")
        mode = inputs.get("mode")
        raw_matrix = inputs.get("A")
        raw_rhs = inputs.get("b")
        raw_solution = inputs.get("target_solution")
        if (
            not isinstance(raw_matrix, list)
            or not 2 <= len(raw_matrix) <= 5
            or not isinstance(raw_rhs, list)
            or len(raw_rhs) != len(raw_matrix)
            or not isinstance(raw_solution, list)
            or len(raw_solution) != len(raw_matrix)
        ):
            raise CandidateParseError("invalid inverse linear-system dimensions")
        size = len(raw_matrix)
        matrix: list[list[int | None]] = []
        for row in raw_matrix:
            if not isinstance(row, list) or len(row) != size:
                raise CandidateParseError("A must be square")
            matrix.append(
                [None if value is None else _integer(value, label="matrix entry") for value in row]
            )
        rhs: list[int | None] = []
        for row in raw_rhs:
            if not isinstance(row, list) or len(row) != 1:
                raise CandidateParseError("b must be a column vector")
            rhs.append(None if row[0] is None else _integer(row[0], label="rhs entry"))
        solution = []
        for row in raw_solution:
            if not isinstance(row, list) or len(row) != 1:
                raise CandidateParseError("target_solution must be a column vector")
            solution.append(fraction_value(row[0], label="solution entry"))
        row_index = _integer(inputs.get("row"), label="row")
        if not 0 <= row_index < size:
            raise CandidateParseError("row is out of range")
        column: int | None = None
        if mode == "matrix_entry":
            column = _integer(inputs.get("column"), label="column")
            if (
                not 0 <= column < size
                or matrix[row_index][column] is not None
                or sum(value is None for row in matrix for value in row) != 1
                or any(value is None for value in rhs)
                or solution[column] == 0
            ):
                raise CandidateParseError("invalid hidden matrix entry")
            matrix[row_index][column] = answer
            expected = (
                rhs[row_index]
                - sum(
                    matrix[row_index][index] * solution[index]
                    for index in range(size)
                    if index != column
                )
            ) / solution[column]
            if expected.denominator != 1 or answer != expected.numerator:
                raise CandidateParseError("incorrect missing matrix entry")
        elif mode == "rhs_entry":
            if (
                rhs[row_index] is not None
                or sum(value is None for value in rhs) != 1
                or any(value is None for row in matrix for value in row)
            ):
                raise CandidateParseError("invalid hidden right-hand-side entry")
            rhs[row_index] = answer
            expected = sum(matrix[row_index][index] * solution[index] for index in range(size))
            if expected.denominator != 1 or answer != expected.numerator:
                raise CandidateParseError("incorrect missing right-hand-side entry")
        else:
            raise CandidateParseError("unsupported inverse linear-system mode")
        for row in range(size):
            if any(value is None for value in matrix[row]):
                raise CandidateParseError("A still has a missing entry")
            reconstructed = sum(matrix[row][column] * solution[column] for column in range(size))
            if reconstructed != rhs[row]:
                raise CandidateParseError("target solution is inconsistent")
        if any(value is None for value in rhs):
            raise CandidateParseError("b still has a missing entry")
        completed_matrix = [[value for value in row if value is not None] for row in matrix]
        completed_rhs = [value for value in rhs if value is not None]
        level, step_checks = verify_optional_steps(
            steps,
            _inverse_linear_system_steps(
                mode,
                completed_matrix,
                completed_rhs,
                solution,
                row_index,
                column if mode == "matrix_entry" else None,
                answer,
            ),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("inverse_parameter_unique", "target_solution_verified", *step_checks),
        )


@register_verifier
class InverseChannelFlowVerifier(SpecVerifierBase):
    verifier_id = "msc76_channel_flow_profile_inverse_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = _inputs_for(spec, "inverse_channel_flow")
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"gradient"}:
            raise CandidateParseError("candidate must contain key gradient")
        gradient = _integer(candidate["gradient"], label="gradient")
        gradient_slope = _integer(inputs.get("gradient_slope"), label="gradient_slope")
        viscosity = _integer(inputs.get("viscosity"), label="viscosity", positive=True)
        height = _integer(inputs.get("height"), label="height", positive=True)
        top_velocity = _integer(inputs.get("top_velocity"), label="top_velocity")
        target_text = inputs.get("target_profile")
        if not isinstance(target_text, str):
            raise CandidateParseError("target_profile must be an expression")
        target = parse_sympy_expression(target_text)
        y = sp.Symbol("y")
        if not target.free_symbols.issubset({y}):
            raise CandidateParseError("target_profile must be in y")
        expected = (
            sp.Rational(gradient, 2 * viscosity) * y * (y - height)
            + sp.Rational(gradient_slope, 6 * viscosity) * y * (y * y - height * height)
            + sp.Rational(top_velocity, height) * y
        )
        if sp.expand(target - expected) != 0:
            raise CandidateParseError("incorrect pressure-gradient parameter")
        level, step_checks = verify_optional_steps(
            steps,
            _inverse_channel_flow_steps(inputs, target),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("target_profile_verified", "unique_gradient_verified", *step_checks),
        )


@register_verifier
class InverseCompositeConductionVerifier(SpecVerifierBase):
    verifier_id = "msc80_composite_conduction_inverse_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = _inputs_for(spec, "inverse_composite_conduction")
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {"thickness"}:
            raise CandidateParseError("candidate must contain key thickness")
        thickness = _integer(candidate["thickness"], label="thickness", positive=True)
        layers = inputs.get("layers")
        missing_layer = _integer(inputs.get("missing_layer"), label="missing_layer")
        left = _integer(inputs.get("left_temperature"), label="left_temperature")
        right = _integer(inputs.get("right_temperature"), label="right_temperature")
        if (
            not isinstance(layers, list)
            or not 1 <= len(layers) <= 8
            or not 0 <= missing_layer < len(layers)
            or left == right
        ):
            raise CandidateParseError("invalid inverse conduction inputs")
        resistance = Fraction(0)
        missing_count = 0
        for index, layer in enumerate(layers):
            if not isinstance(layer, list) or len(layer) != 2:
                raise CandidateParseError("layers must be [thickness, conductivity]")
            conductivity = _integer(
                layer[1],
                label="conductivity",
                positive=True,
            )
            if index == missing_layer:
                if layer[0] is not None:
                    raise CandidateParseError("selected layer is not hidden")
                missing_count += 1
                resistance += Fraction(thickness, conductivity)
            else:
                layer_thickness = _integer(
                    layer[0],
                    label="layer thickness",
                    positive=True,
                )
                resistance += Fraction(layer_thickness, conductivity)
        if missing_count != 1:
            raise CandidateParseError("exactly one layer thickness must be hidden")
        target_flux = fraction_value(inputs.get("target_flux"), label="target_flux")
        if Fraction(left - right, 1) / resistance != target_flux:
            raise CandidateParseError("incorrect missing layer thickness")
        level, step_checks = verify_optional_steps(
            steps,
            _inverse_conduction_steps(inputs),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("target_flux_verified", "unique_thickness_verified", *step_checks),
        )


@register_verifier
class InversePopulationEquilibriaVerifier(SpecVerifierBase):
    verifier_id = "msc92_population_equilibria_inverse_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = _inputs_for(spec, "inverse_population_equilibria")
        candidate = parse_json_answer(candidate_answer)
        model = inputs.get("model")
        if model == "logistic_harvesting":
            if not isinstance(candidate, dict) or set(candidate) != {"harvest"}:
                raise CandidateParseError("candidate must contain key harvest")
            harvest = _integer(candidate["harvest"], label="harvest", positive=True)
            growth = _integer(inputs.get("growth"), label="growth", positive=True)
            capacity = _integer(
                inputs.get("carrying_capacity"),
                label="carrying_capacity",
                positive=True,
            )
            target = inputs.get("target_equilibrium")
            if not isinstance(target, list) or len(target) != 1:
                raise CandidateParseError("target equilibrium must be [N]")
            equilibrium = fraction_value(target[0], label="target equilibrium")
            expected = growth * (capacity * equilibrium - equilibrium * equilibrium) / capacity
            if equilibrium < 0 or expected.denominator != 1 or harvest != expected.numerator:
                raise CandidateParseError("incorrect harvesting parameter")
        elif model == "lotka_volterra":
            if not isinstance(candidate, dict) or set(candidate) != {"gamma"}:
                raise CandidateParseError("candidate must contain key gamma")
            gamma = _integer(candidate["gamma"], label="gamma", positive=True)
            alpha = _integer(inputs.get("alpha"), label="alpha", positive=True)
            beta = _integer(inputs.get("beta"), label="beta", positive=True)
            delta = _integer(inputs.get("delta"), label="delta", positive=True)
            target = inputs.get("target_equilibrium")
            if not isinstance(target, list) or len(target) != 2:
                raise CandidateParseError("target equilibrium must be [x,y]")
            x, y = (fraction_value(value, label="target coordinate") for value in target)
            expected = delta * x
            if (
                x <= 0
                or y != Fraction(alpha, beta)
                or expected.denominator != 1
                or gamma != expected.numerator
            ):
                raise CandidateParseError("incorrect Lotka-Volterra parameter")
        elif model == "sir":
            if not isinstance(candidate, dict) or set(candidate) != {"gamma"}:
                raise CandidateParseError("candidate must contain key gamma")
            gamma = _integer(candidate["gamma"], label="gamma", positive=True)
            mu = _integer(inputs.get("mu"), label="mu", positive=True)
            beta = _integer(inputs.get("beta"), label="beta", positive=True)
            population = _integer(
                inputs.get("population"),
                label="population",
                positive=True,
            )
            susceptible = fraction_value(
                inputs.get("target_susceptible"),
                label="target_susceptible",
            )
            expected = beta * susceptible - mu
            if (
                susceptible <= 0
                or susceptible >= population
                or beta * population <= gamma + mu
                or expected.denominator != 1
                or gamma != expected.numerator
            ):
                raise CandidateParseError("incorrect SIR recovery parameter")
        else:
            raise CandidateParseError("unsupported inverse population model")
        level, step_checks = verify_optional_steps(
            steps,
            _inverse_population_steps(inputs),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("inverse_parameter_unique", "target_equilibrium_verified", *step_checks),
        )


@register_verifier
class ErrorDetectionCombinatorialVerifier(SpecVerifierBase):
    verifier_id = "msc05_combinatorial_counting_error_detection_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = _inputs_for(spec, "error_detection_combinatorial_counting")
        base_inputs = {key: value for key, value in inputs.items() if key != "derivation"}
        mode, values = CombinatorialCountingVerifier._parse_spec(
            {
                "spec_version": 1,
                "task_type": "combinatorial_counting",
                "inputs": base_inputs,
            }
        )
        derivation = inputs.get("derivation")
        if not isinstance(derivation, list) or len(derivation) != 3:
            raise CandidateParseError("derivation must contain three steps")
        if mode == "multinomial":
            total = values["total"]
            parts = values["parts"]
            assert isinstance(total, int) and isinstance(parts, list)
            expected_labels = [
                "n_factorial",
                "factorial_denominator",
                "multinomial_count",
            ]
            expected_values = [
                math.factorial(total),
                math.prod(math.factorial(part) for part in parts),
                math.factorial(total) // math.prod(math.factorial(part) for part in parts),
            ]
        elif mode == "derangement":
            count = values["count"]
            forbidden = values["forbidden_positions"]
            assert isinstance(count, int) and isinstance(forbidden, list)
            valid = _restricted_derangement(count, len(forbidden))
            expected_labels = [
                "single_fixed_point_sum",
                "union_count",
                "valid_permutation_count",
            ]
            expected_values = [
                len(forbidden) * math.factorial(count - 1),
                math.factorial(count) - valid,
                valid,
            ]
        else:
            limit = values["limit"]
            primes = values["primes"]
            assert isinstance(limit, int) and isinstance(primes, list)
            coprime = _inclusion_exclusion_count(limit, primes)
            expected_labels = [
                "single_prime_multiple_sum",
                "union_count",
                "coprime_count",
            ]
            expected_values = [
                sum(limit // prime for prime in primes),
                limit - coprime,
                coprime,
            ]
        mismatches = []
        for index, (step, label, expected) in enumerate(
            zip(derivation, expected_labels, expected_values, strict=True)
        ):
            if not isinstance(step, dict) or step.get("label") != label:
                raise CandidateParseError("derivation labels do not match the method")
            value = step.get("value")
            if isinstance(value, bool) or not isinstance(value, int):
                raise CandidateParseError("derivation values must be integers")
            if value != expected:
                mismatches.append(index)
        if len(mismatches) != 1:
            raise CandidateParseError("derivation must contain exactly one flaw")
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "flawed_step",
            "corrected_value",
        }:
            raise CandidateParseError("candidate must contain flaw and correction")
        flawed_step = candidate["flawed_step"]
        corrected = candidate["corrected_value"]
        if isinstance(flawed_step, bool) or not isinstance(flawed_step, int):
            raise CandidateParseError("flawed_step must be an integer")
        if isinstance(corrected, bool) or not isinstance(corrected, int):
            raise CandidateParseError("corrected_value must be an integer")
        if flawed_step != mismatches[0] or corrected != expected_values[flawed_step]:
            raise CandidateParseError("incorrect flaw diagnosis or correction")
        level, step_checks = verify_optional_steps(
            steps,
            _error_detection_steps(expected_labels, expected_values, derivation),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("flaw_localized", "corrected_value_verified", *step_checks),
        )


@register_verifier
class ErrorDetectionPolynomialRingVerifier(SpecVerifierBase):
    verifier_id = "msc16_polynomial_ring_division_error_detection_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = _inputs_for(spec, "error_detection_polynomial_ring")
        base_inputs = {key: value for key, value in inputs.items() if key != "derivation"}
        prime, dividend, divisor = PolynomialRingDivisionVerifier._parse_spec(
            {
                "spec_version": 1,
                "task_type": "polynomial_ring_division",
                "inputs": base_inputs,
            }
        )
        quotient, remainder = _divmod_poly(dividend, divisor, prime)
        expected_values = [quotient, remainder, _monic_gcd(dividend, divisor, prime)]
        expected_labels = ["quotient", "remainder", "gcd"]
        derivation = inputs.get("derivation")
        if not isinstance(derivation, list) or len(derivation) != 3:
            raise CandidateParseError("derivation must contain three steps")
        mismatches = []
        for index, (step, label, expected) in enumerate(
            zip(derivation, expected_labels, expected_values, strict=True)
        ):
            if not isinstance(step, dict) or step.get("label") != label:
                raise CandidateParseError("derivation labels do not match division")
            value = step.get("value")
            if not isinstance(value, list) or any(
                isinstance(entry, bool) or not isinstance(entry, int) for entry in value
            ):
                raise CandidateParseError("derivation values must be coefficient lists")
            if value != expected:
                mismatches.append(index)
        if len(mismatches) != 1:
            raise CandidateParseError("derivation must contain exactly one flaw")
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "flawed_step",
            "corrected_value",
        }:
            raise CandidateParseError("candidate must contain flaw and correction")
        flawed_step = candidate["flawed_step"]
        corrected = candidate["corrected_value"]
        if isinstance(flawed_step, bool) or not isinstance(flawed_step, int):
            raise CandidateParseError("flawed_step must be an integer")
        if not isinstance(corrected, list) or any(
            isinstance(entry, bool) or not isinstance(entry, int) for entry in corrected
        ):
            raise CandidateParseError("corrected_value must be a coefficient list")
        if (
            flawed_step != mismatches[0]
            or not 0 <= flawed_step < 3
            or corrected != expected_values[flawed_step]
        ):
            raise CandidateParseError("incorrect flaw diagnosis or correction")
        level, step_checks = verify_optional_steps(
            steps,
            _error_detection_steps(expected_labels, expected_values, derivation),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("flaw_localized", "corrected_coefficients_verified", *step_checks),
        )


@register_verifier
class ErrorDetectionSimplicialVerifier(SpecVerifierBase):
    verifier_id = "msc55_simplicial_complex_homology_error_detection_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        vertices, edges, triangles = _parse_simplicial_inputs(spec)
        inputs = spec["inputs"]
        boundary1, boundary2 = _boundary_matrices(vertices, edges, triangles)
        expected_values = [
            boundary1,
            boundary2,
            vertices - len(edges) + len(triangles),
            _betti_numbers(vertices, edges, triangles),
        ]
        expected_labels = [
            "boundary_1",
            "boundary_2",
            "euler_characteristic",
            "betti_numbers",
        ]
        derivation = inputs.get("derivation")
        if not isinstance(derivation, list) or len(derivation) != 4:
            raise CandidateParseError("derivation must contain four steps")
        mismatches = []
        for index, (step, label, expected) in enumerate(
            zip(derivation, expected_labels, expected_values, strict=True)
        ):
            if not isinstance(step, dict) or step.get("label") != label:
                raise CandidateParseError("derivation labels do not match homology")
            if not _json_exact_equal(step.get("value"), expected):
                mismatches.append(index)
        if len(mismatches) != 1:
            raise CandidateParseError("derivation must contain exactly one flaw")
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "flawed_step",
            "corrected_value",
        }:
            raise CandidateParseError("candidate must contain flaw and correction")
        flawed_step = candidate["flawed_step"]
        if isinstance(flawed_step, bool) or not isinstance(flawed_step, int):
            raise CandidateParseError("flawed_step must be an integer")
        if (
            flawed_step != mismatches[0]
            or not 0 <= flawed_step < 4
            or not _json_exact_equal(
                candidate["corrected_value"],
                expected_values[flawed_step],
            )
        ):
            raise CandidateParseError("incorrect flaw diagnosis or correction")
        level, step_checks = verify_optional_steps(
            steps,
            _error_detection_steps(expected_labels, expected_values, derivation),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("flaw_localized", "corrected_topology_verified", *step_checks),
        )


@register_verifier
class ErrorDetectionLinearCodeVerifier(SpecVerifierBase):
    verifier_id = "msc94_linear_code_error_detection_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        inputs = _inputs_for(spec, "error_detection_linear_code")
        expected = _analyze_linear_code_inputs(inputs)
        expected_rate = expected["rate"]
        assert isinstance(expected_rate, Fraction)
        expected_values = [
            expected["syndrome"],
            expected["codeword"],
            expected["minimum_distance"],
            fraction_text(expected_rate),
        ]
        expected_labels = [
            "syndrome",
            "decoded_codeword",
            "minimum_distance",
            "rate",
        ]
        derivation = inputs.get("derivation")
        if not isinstance(derivation, list) or len(derivation) != 4:
            raise CandidateParseError("derivation must contain four steps")
        mismatches = []
        for index, (step, label, expected_value) in enumerate(
            zip(derivation, expected_labels, expected_values, strict=True)
        ):
            if not isinstance(step, dict) or step.get("label") != label:
                raise CandidateParseError("derivation labels do not match decoding")
            if not _json_exact_equal(step.get("value"), expected_value):
                mismatches.append(index)
        if len(mismatches) != 1:
            raise CandidateParseError("derivation must contain exactly one flaw")
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "flawed_step",
            "corrected_value",
        }:
            raise CandidateParseError("candidate must contain flaw and correction")
        flawed_step = candidate["flawed_step"]
        if isinstance(flawed_step, bool) or not isinstance(flawed_step, int):
            raise CandidateParseError("flawed_step must be an integer")
        if flawed_step != mismatches[0] or not 0 <= flawed_step < 4:
            raise CandidateParseError("incorrect flawed step")
        corrected = candidate["corrected_value"]
        if flawed_step == 3:
            if fraction_value(corrected, label="corrected rate") != expected_rate:
                raise CandidateParseError("incorrect corrected rate")
        elif not _json_exact_equal(corrected, expected_values[flawed_step]):
            raise CandidateParseError("incorrect corrected value")
        level, step_checks = verify_optional_steps(
            steps,
            _error_detection_steps(expected_labels, expected_values, derivation),
        )
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("flaw_localized", "corrected_decoding_verified", *step_checks),
        )
