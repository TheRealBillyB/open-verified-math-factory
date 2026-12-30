from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import factorial
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

Complex = tuple[Fraction, Fraction]

_MAX_POWER_TERMS = 12
_MAX_COEFFICIENTS = 12
_MAX_SECOND_COEFFICIENTS = 10
_MAX_COMPONENT_NUMERATOR = 10_000
_MAX_COMPONENT_DENOMINATOR = 1_000
_MAX_SPECIAL_PARAMETER = 24
_MAX_SPECIAL_NUMERATOR = 100_000
_MAX_SPECIAL_DENOMINATOR = 10_000
_MAX_VECTOR_DIMENSION = 12
_MAX_MATRIX_DIMENSION = 12
_MAX_INTEGER_ENTRY = 10_000


def _require_mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CandidateParseError(f"{label} must be an object")
    return value


def _require_int(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside the supported bounds")
    return value


def _bounded_fraction(
    value: object,
    *,
    label: str,
    numerator_bound: int = _MAX_COMPONENT_NUMERATOR,
    denominator_bound: int = _MAX_COMPONENT_DENOMINATOR,
) -> Fraction:
    result = fraction_value(value, label=label)
    if abs(result.numerator) > numerator_bound or result.denominator > denominator_bound:
        raise CandidateParseError(f"{label} is outside the supported bounds")
    return result


def _parse_complex(value: object, *, label: str) -> Complex:
    if not isinstance(value, list) or len(value) != 2:
        raise CandidateParseError(f"{label} must be a [real,imag] pair")
    return (
        _bounded_fraction(value[0], label=f"{label} real part"),
        _bounded_fraction(value[1], label=f"{label} imaginary part"),
    )


def _parse_complex_list(
    value: object,
    *,
    label: str,
    minimum_length: int,
    maximum_length: int,
) -> list[Complex]:
    if not isinstance(value, list) or not minimum_length <= len(value) <= maximum_length:
        raise CandidateParseError(f"{label} must be a bounded complex list")
    return [_parse_complex(item, label=f"{label}[{index}]") for index, item in enumerate(value)]


def _complex_pair(value: Complex) -> list[str]:
    return [fraction_text(value[0]), fraction_text(value[1])]


def _complex_add(left: Complex, right: Complex) -> Complex:
    return left[0] + right[0], left[1] + right[1]


def _complex_mul(left: Complex, right: Complex) -> Complex:
    return (
        left[0] * right[0] - left[1] * right[1],
        left[0] * right[1] + left[1] * right[0],
    )


def _complex_scale(value: Complex, scalar: Fraction) -> Complex:
    return value[0] * scalar, value[1] * scalar


def _complex_list_text(values: Sequence[Complex]) -> list[list[str]]:
    return [_complex_pair(value) for value in values]


def _partial_sums(coefficients: Sequence[Complex], point: Complex) -> list[Complex]:
    sums: list[Complex] = []
    total: Complex = (Fraction(0), Fraction(0))
    power: Complex = (Fraction(1), Fraction(0))
    for coefficient in coefficients:
        total = _complex_add(total, _complex_mul(coefficient, power))
        sums.append(total)
        power = _complex_mul(power, point)
    return sums


def _cauchy_product(first: Sequence[Complex], second: Sequence[Complex]) -> list[Complex]:
    product: list[Complex] = [
        (Fraction(0), Fraction(0)) for _ in range(len(first) + len(second) - 1)
    ]
    for first_index, first_value in enumerate(first):
        for second_index, second_value in enumerate(second):
            index = first_index + second_index
            product[index] = _complex_add(
                product[index],
                _complex_mul(first_value, second_value),
            )
    return product


def _alias_input(inputs: Mapping[str, Any], primary: str, *aliases: str) -> object:
    if primary in inputs:
        return inputs[primary]
    for alias in aliases:
        if alias in inputs:
            return inputs[alias]
    return None


@register_verifier
class ComplexPowerSeriesVerifier(L3SpecVerifierBase):
    verifier_id = "msc30_complex_power_series_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        spec = _require_mapping(spec, label="problem_spec")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "complex_power_series":
            raise CandidateParseError("unexpected task_type for complex power series")
        inputs = _require_mapping(spec.get("inputs"), label="problem_spec inputs")
        mode = inputs.get("mode")
        point = _parse_complex(inputs.get("z"), label="z")
        second = _parse_complex_list(
            _alias_input(inputs, "second_coefficients", "second"),
            label="second_coefficients",
            minimum_length=1,
            maximum_length=_MAX_SECOND_COEFFICIENTS,
        )
        if mode == "geometric":
            initial = _parse_complex(
                _alias_input(inputs, "initial", "a"),
                label="initial",
            )
            ratio = _bounded_fraction(
                _alias_input(inputs, "q", "ratio"),
                label="ratio q",
            )
            if ratio == 0:
                raise CandidateParseError("geometric ratio must be nonzero")
            terms = _require_int(
                _alias_input(inputs, "terms", "n"),
                label="terms",
                minimum=1,
                maximum=_MAX_POWER_TERMS,
            )
            coefficients: list[Complex] = []
            current = initial
            for _ in range(terms):
                coefficients.append(current)
                current = _complex_scale(current, ratio)
            radius = fraction_text(Fraction(1) / abs(ratio))
            radius_step = step_text(
                "ratio_radius",
                ratio=fraction_text(ratio),
                radius=radius,
                coefficients=_complex_list_text(coefficients),
            )
        elif mode == "polynomial":
            coefficients = _parse_complex_list(
                inputs.get("coefficients"),
                label="coefficients",
                minimum_length=1,
                maximum_length=_MAX_COEFFICIENTS,
            )
            if coefficients[-1] == (Fraction(0), Fraction(0)):
                raise CandidateParseError("polynomial coefficients must end nonzero")
            radius = "infinity"
            radius_step = step_text(
                "ratio_radius",
                radius=radius,
                coefficients=_complex_list_text(coefficients),
            )
        else:
            raise CandidateParseError("mode must be geometric or polynomial")
        partial_sums = _partial_sums(coefficients, point)
        cauchy_product = _cauchy_product(coefficients, second)
        answer = {
            "coefficients": _complex_list_text(coefficients),
            "radius": radius,
            "partial_sums": _complex_list_text(partial_sums),
            "cauchy_product": _complex_list_text(cauchy_product),
        }
        steps = (
            radius_step,
            step_text("partial_sums", partial_sums=answer["partial_sums"]),
            step_text("cauchy_product", cauchy_product=answer["cauchy_product"]),
        )
        return answer, steps


@register_verifier
class GammaBetaVerifier(L3SpecVerifierBase):
    verifier_id = "msc33_gamma_beta_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        spec = _require_mapping(spec, label="problem_spec")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "gamma_beta":
            raise CandidateParseError("unexpected task_type for gamma/beta verifier")
        inputs = _require_mapping(spec.get("inputs"), label="problem_spec inputs")
        n = _require_int(
            inputs.get("n"),
            label="n",
            minimum=1,
            maximum=_MAX_SPECIAL_PARAMETER,
        )
        m = _require_int(
            inputs.get("m"),
            label="m",
            minimum=1,
            maximum=_MAX_SPECIAL_PARAMETER,
        )
        k = _require_int(
            inputs.get("k"),
            label="k",
            minimum=0,
            maximum=_MAX_SPECIAL_PARAMETER,
        )
        x = _bounded_fraction(
            inputs.get("x"),
            label="x",
            numerator_bound=_MAX_SPECIAL_NUMERATOR,
            denominator_bound=_MAX_SPECIAL_DENOMINATOR,
        )
        gamma_integer = factorial(n - 1)
        gamma_half = Fraction(factorial(2 * n), (4**n) * factorial(n))
        beta = Fraction(factorial(m - 1) * factorial(n - 1), factorial(m + n - 1))
        pochhammer = Fraction(1)
        for index in range(k):
            pochhammer *= x + index
        answer = {
            "gamma_integer": fraction_text(Fraction(gamma_integer)),
            "gamma_half_over_sqrt_pi": fraction_text(gamma_half),
            "beta": fraction_text(beta),
            "pochhammer": fraction_text(pochhammer),
        }
        steps = (
            step_text(
                "gamma_recurrence",
                n=n,
                gamma_integer=answer["gamma_integer"],
                gamma_half_over_sqrt_pi=answer["gamma_half_over_sqrt_pi"],
            ),
            step_text(
                "beta_factorial",
                m=m,
                n=n,
                beta=answer["beta"],
            ),
            step_text(
                "pochhammer_product",
                x=fraction_text(x),
                k=k,
                pochhammer=answer["pochhammer"],
            ),
        )
        return answer, steps


@register_verifier
class NormedSpaceVerifier(L3SpecVerifierBase):
    verifier_id = "msc46_normed_space_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        spec = _require_mapping(spec, label="problem_spec")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "normed_space":
            raise CandidateParseError("unexpected task_type for normed-space verifier")
        inputs = _require_mapping(spec.get("inputs"), label="problem_spec inputs")
        v = self._parse_vector(inputs.get("v"), label="v")
        w = self._parse_vector(inputs.get("w"), label="w")
        if len(v) != len(w):
            raise CandidateParseError("v and w must have the same length")
        matrix = self._parse_matrix(inputs.get("A"))
        norm_1 = sum(abs(value) for value in v)
        norm_2_squared = sum(value * value for value in v)
        norm_infinity = max(abs(value) for value in v)
        matrix_norm_1 = max(
            sum(abs(matrix[row][column]) for row in range(len(matrix)))
            for column in range(len(matrix[0]))
        )
        matrix_norm_infinity = max(sum(abs(value) for value in row) for row in matrix)
        dual_pairing = sum(v_value * w_value for v_value, w_value in zip(v, w, strict=True))
        holder_margin = norm_1 * max(abs(value) for value in w) - abs(dual_pairing)
        holder_holds = holder_margin >= 0
        answer = {
            "norm_1": norm_1,
            "norm_2_squared": norm_2_squared,
            "norm_infinity": norm_infinity,
            "matrix_norm_1": matrix_norm_1,
            "matrix_norm_infinity": matrix_norm_infinity,
            "dual_pairing": fraction_text(Fraction(dual_pairing)),
            "holder_margin": fraction_text(Fraction(holder_margin)),
            "holder_holds": holder_holds,
        }
        steps = (
            step_text(
                "vector_norms",
                norm_1=norm_1,
                norm_2_squared=norm_2_squared,
                norm_infinity=norm_infinity,
            ),
            step_text(
                "operator_norms",
                matrix_norm_1=matrix_norm_1,
                matrix_norm_infinity=matrix_norm_infinity,
            ),
            step_text(
                "holder_pairing",
                dual_pairing=answer["dual_pairing"],
                holder_margin=answer["holder_margin"],
                holder_holds=holder_holds,
            ),
        )
        return answer, steps

    @staticmethod
    def _parse_vector(value: object, *, label: str) -> list[int]:
        if not isinstance(value, list) or not 1 <= len(value) <= _MAX_VECTOR_DIMENSION:
            raise CandidateParseError(f"{label} must be a bounded nonempty vector")
        result: list[int] = []
        for item in value:
            if (
                isinstance(item, bool)
                or not isinstance(item, int)
                or abs(item) > _MAX_INTEGER_ENTRY
            ):
                raise CandidateParseError(f"{label} entries must be bounded integers")
            result.append(item)
        return result

    @staticmethod
    def _parse_matrix(value: object) -> list[list[int]]:
        if not isinstance(value, list) or not 1 <= len(value) <= _MAX_MATRIX_DIMENSION:
            raise CandidateParseError("A must be a bounded nonempty matrix")
        matrix: list[list[int]] = []
        column_count: int | None = None
        for row in value:
            if not isinstance(row, list) or not 1 <= len(row) <= _MAX_MATRIX_DIMENSION:
                raise CandidateParseError("A rows must be bounded nonempty vectors")
            if column_count is None:
                column_count = len(row)
            elif len(row) != column_count:
                raise CandidateParseError("A must be rectangular")
            parsed_row: list[int] = []
            for item in row:
                if (
                    isinstance(item, bool)
                    or not isinstance(item, int)
                    or abs(item) > _MAX_INTEGER_ENTRY
                ):
                    raise CandidateParseError("A entries must be bounded integers")
                parsed_row.append(item)
            matrix.append(parsed_row)
        return matrix
