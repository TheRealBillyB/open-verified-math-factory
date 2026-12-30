from __future__ import annotations

import random
from fractions import Fraction
from math import factorial
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

Complex = tuple[Fraction, Fraction]

_MAX_POWER_TERMS = 12
_MAX_COEFFICIENTS = 12
_MAX_SECOND_COEFFICIENTS = 10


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


def _complex_text(value: Complex) -> str:
    real, imaginary = value
    if imaginary == 0:
        return f"({fraction_text(real)})"
    magnitude = fraction_text(abs(imaginary))
    if real == 0:
        sign = "-" if imaginary < 0 else ""
        return f"({sign}{magnitude}i)"
    sign = "+" if imaginary > 0 else "-"
    return f"({fraction_text(real)} {sign} {magnitude}i)"


def _random_fraction(
    rng: random.Random,
    numerator_bound: int,
    denominator_bound: int,
) -> Fraction:
    return Fraction(
        rng.randint(-numerator_bound, numerator_bound),
        rng.randint(1, denominator_bound),
    )


def _random_complex(
    rng: random.Random,
    numerator_bound: int,
    denominator_bound: int,
) -> Complex:
    return (
        _random_fraction(rng, numerator_bound, denominator_bound),
        _random_fraction(rng, numerator_bound, denominator_bound),
    )


def _complex_list_text(values: list[Complex]) -> list[list[str]]:
    return [_complex_pair(value) for value in values]


def _complex_list_key(values: list[Complex]) -> str:
    return ";".join(f"{fraction_text(real)},{fraction_text(imag)}" for real, imag in values)


def _coefficient_count_text(count: int) -> str:
    return f"{count} coefficient" + ("" if count == 1 else "s")


_COMPLEX_OUTPUT_CONVENTION = (
    "Every complex number in coefficients, partial_sums, and cauchy_product "
    "must be encoded as a [real, imag] pair of exact rational strings, for "
    'example ["34", "-78"]. '
)


def _coeff_assignment_text(name: str, values: list[Complex]) -> str:
    return ", ".join(
        f"{name}_{index} = {_complex_text(value)}" for index, value in enumerate(values)
    )


def _polynomial_text(coefficients: list[Complex], variable: str = "z") -> str:
    terms: list[str] = []
    for power, coefficient in enumerate(coefficients):
        if coefficient == (Fraction(0), Fraction(0)):
            continue
        if power == 0:
            terms.append(_complex_text(coefficient))
        elif power == 1:
            terms.append(f"{_complex_text(coefficient)} {variable}")
        else:
            terms.append(f"{_complex_text(coefficient)} {variable}^{power}")
    return " + ".join(terms) if terms else "0"


def _partial_sums(coefficients: list[Complex], point: Complex) -> list[Complex]:
    result: list[Complex] = []
    total: Complex = (Fraction(0), Fraction(0))
    power: Complex = (Fraction(1), Fraction(0))
    for coefficient in coefficients:
        total = _complex_add(total, _complex_mul(coefficient, power))
        result.append(total)
        power = _complex_mul(power, point)
    return result


def _cauchy_product(first: list[Complex], second: list[Complex]) -> list[Complex]:
    result: list[Complex] = [
        (Fraction(0), Fraction(0)) for _ in range(len(first) + len(second) - 1)
    ]
    for first_index, first_value in enumerate(first):
        for second_index, second_value in enumerate(second):
            index = first_index + second_index
            result[index] = _complex_add(
                result[index],
                _complex_mul(first_value, second_value),
            )
    return result


@register_generator
class ComplexPowerSeriesGenerator(L3SpecGenerator):
    generator_id = "msc30_complex_power_series_v1"
    verifier_id = "msc30_complex_power_series_verifier_v1"
    msc_codes = ("30B10",)
    msc_primary = "30"
    branch_name = "complex_power_series"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc30_complex_power_series_family"
    seed_scope = "msc30_complex_power_series_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        numerator_bound = 4 + 2 * difficulty
        denominator_bound = 1 + difficulty // 2
        mode = "geometric" if rng.randrange(2) else "polynomial"
        z = _random_complex(rng, numerator_bound, denominator_bound)
        second_length = rng.randint(1, min(_MAX_SECOND_COEFFICIENTS, 1 + difficulty // 2))
        second = [
            _random_complex(rng, numerator_bound, denominator_bound) for _ in range(second_length)
        ]
        if mode == "geometric":
            initial = _random_complex(rng, numerator_bound, denominator_bound)
            if initial == (Fraction(0), Fraction(0)):
                initial = (Fraction(1), Fraction(0))
            q = Fraction(0)
            while q == 0:
                q = _random_fraction(rng, numerator_bound, denominator_bound)
            terms = rng.randint(
                1 + difficulty // 4,
                2 + difficulty // 2,
            )
            terms = min(terms, _MAX_POWER_TERMS)
            coefficients: list[Complex] = []
            current = initial
            for _ in range(terms):
                coefficients.append(current)
                current = _complex_scale(current, q)
            radius = fraction_text(Fraction(1) / abs(q))
            inputs = {
                "mode": "geometric",
                "initial": _complex_pair(initial),
                "q": fraction_text(q),
                "terms": terms,
                "z": _complex_pair(z),
                "second_coefficients": _complex_list_text(second),
            }
            structure_key = (
                "complex_power_series:geometric"
                f":initial={_complex_list_key([initial])}"
                f":q={fraction_text(q)}:terms={terms}:z={_complex_list_key([z])}"
                f":second={_complex_list_key(second)}"
            )
        else:
            lower = 1 + difficulty // 5
            upper = max(lower, 1 + difficulty // 2)
            length = min(_MAX_COEFFICIENTS, rng.randint(lower, upper))
            coefficients = [
                _random_complex(rng, numerator_bound, denominator_bound) for _ in range(length)
            ]
            if coefficients[-1] == (Fraction(0), Fraction(0)):
                coefficients[-1] = (Fraction(1), Fraction(0))
            radius = "infinity"
            inputs = {
                "mode": "polynomial",
                "coefficients": _complex_list_text(coefficients),
                "z": _complex_pair(z),
                "second_coefficients": _complex_list_text(second),
            }
            structure_key = (
                "complex_power_series:polynomial"
                f":coefficients={_complex_list_key(coefficients)}"
                f":z={_complex_list_key([z])}"
                f":second={_complex_list_key(second)}"
            )
        partial_sums = _partial_sums(coefficients, z)
        cauchy_product = _cauchy_product(coefficients, second)
        answer = {
            "coefficients": _complex_list_text(coefficients),
            "radius": radius,
            "partial_sums": _complex_list_text(partial_sums),
            "cauchy_product": _complex_list_text(cauchy_product),
        }
        if mode == "geometric":
            radius_step = step_text(
                "ratio_radius",
                ratio=fraction_text(q),
                radius=radius,
                coefficients=answer["coefficients"],
            )
        else:
            radius_step = step_text(
                "ratio_radius",
                radius=radius,
                coefficients=answer["coefficients"],
            )
        steps = (
            radius_step,
            step_text("partial_sums", partial_sums=answer["partial_sums"]),
            step_text("cauchy_product", cauchy_product=answer["cauchy_product"]),
        )
        spec = {
            "spec_version": 1,
            "task_type": "complex_power_series",
            "inputs": inputs,
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "coefficients",
                    "radius",
                    "partial_sums",
                    "cauchy_product",
                ],
                "complex_pair": "[real,imag] exact rational strings",
            },
        }
        return spec, json_answer(answer), steps, structure_key

    def _second_series_description(self, values: dict[str, Any]) -> str:
        second = values["second_coefficients"]
        complex_second = [(Fraction(pair[0]), Fraction(pair[1])) for pair in second]
        assignments = _coeff_assignment_text("b", complex_second)
        return (
            f"The second finite series has {_coefficient_count_text(len(second))}: {assignments}."
        )

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        z = _complex_text((Fraction(values["z"][0]), Fraction(values["z"][1])))
        second_text = self._second_series_description(values)
        if values["mode"] == "geometric":
            initial = _complex_text(
                (Fraction(values["initial"][0]), Fraction(values["initial"][1]))
            )
            return (
                "Consider the finite power series P(z) = sum_{j=0}^{n-1} a_j z^j "
                f"with a_j = a q^j, where a = {initial}, q = {values['q']}, "
                f"and n = {values['terms']}. The evaluation point is z = {z}. "
                f"{second_text} Compute the coefficients [a_0, ..., a_(n-1)], "
                "the exact radius of convergence R = 1/|q|, the partial sums "
                f"S_n = sum_{{j=0}}^{{n-1}} a_j z^j for n = 1, ..., {values['terms']}, "
                "and the Cauchy product coefficients d_k = sum_{i+j=k} a_i b_j. "
                "Return a JSON object with keys coefficients, radius, "
                "partial_sums, and cauchy_product. " + _COMPLEX_OUTPUT_CONVENTION
            )
        coefficients = [(Fraction(pair[0]), Fraction(pair[1])) for pair in values["coefficients"]]
        return (
            "Consider the finite polynomial power series "
            f"P(z) = {_polynomial_text(coefficients)} with "
            f"{_coefficient_count_text(len(coefficients))} c_0, ..., c_(N-1) in "
            "ascending degree order. " + _coeff_assignment_text("c", coefficients) + ". "
            f"The evaluation point is z = {z}. {second_text} Compute the full "
            "coefficient list, the radius of convergence, the partial sums "
            "S_n = sum_{j=0}^{n-1} c_j z^j for n = 1, ..., N, and the Cauchy "
            "product coefficients d_k = sum_{i+j=k} c_i b_j. Return a JSON "
            "object with keys coefficients, radius, partial_sums, and "
            "cauchy_product. " + _COMPLEX_OUTPUT_CONVENTION
        )


@register_generator
class ComplexPowerSeriesWordProblemGenerator(ComplexPowerSeriesGenerator):
    generator_id = "msc30_complex_power_series_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        z = _complex_text((Fraction(values["z"][0]), Fraction(values["z"][1])))
        second_text = self._second_series_description(values)
        if values["mode"] == "geometric":
            initial = _complex_text(
                (Fraction(values["initial"][0]), Fraction(values["initial"][1]))
            )
            return (
                "A geometric generating function has its first coefficient "
                f"a_0 = {initial} and common ratio q = {values['q']}. Truncate "
                f"it after n = {values['terms']} terms so a_j = a_0 q^j. "
                f"Evaluate at z = {z}. {second_text} Write down all truncated "
                "coefficients, find the convergence radius R = 1/|q|, list the "
                "successive partial sums at the evaluation point, and form the "
                "Cauchy product coefficients d_k = sum_{i+j=k} a_i b_j with the "
                "companion series. Return JSON with keys coefficients, radius, "
                "partial_sums, and cauchy_product. " + _COMPLEX_OUTPUT_CONVENTION
            )
        coefficients = [(Fraction(pair[0]), Fraction(pair[1])) for pair in values["coefficients"]]
        return (
            "A polynomial generating function is given in ascending degree "
            f"order by {_coefficient_count_text(len(coefficients))}: "
            + _coeff_assignment_text("c", coefficients)
            + f". Thus P(z) = {_polynomial_text(coefficients)}. Use the evaluation "
            f"point z = {z}. {second_text} Report the coefficient list, the radius "
            "of convergence, every partial sum from one through all terms, and "
            "the Cauchy product coefficients d_k = sum_{i+j=k} c_i b_j with the "
            "companion series. Return JSON with keys coefficients, radius, "
            "partial_sums, and cauchy_product. " + _COMPLEX_OUTPUT_CONVENTION
        )


@register_generator
class GammaBetaGenerator(L3SpecGenerator):
    generator_id = "msc33_gamma_beta_v1"
    verifier_id = "msc33_gamma_beta_verifier_v1"
    msc_codes = ("33B15",)
    msc_primary = "33"
    branch_name = "gamma_beta_functions"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc33_gamma_beta_family"
    seed_scope = "msc33_gamma_beta_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        n = rng.randint(1, min(16, 2 + difficulty))
        m = rng.randint(1, min(16, 2 + difficulty))
        k = rng.randint(0, min(16, 1 + difficulty))
        numerator_bound = 2 + 3 * difficulty
        denominator_bound = 1 + difficulty // 2
        x = _random_fraction(rng, numerator_bound, denominator_bound)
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
        spec = {
            "spec_version": 1,
            "task_type": "gamma_beta",
            "inputs": {
                "n": n,
                "m": m,
                "x": fraction_text(x),
                "k": k,
            },
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "gamma_integer",
                    "gamma_half_over_sqrt_pi",
                    "beta",
                    "pochhammer",
                ],
            },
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
        structure_key = f"gamma_beta:n={n}:m={m}:k={k}:x={fraction_text(x)}"
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "For the Gamma, Beta, and rising-factorial functions, take "
            f"n = {values['n']}, m = {values['m']}, x = {values['x']}, and "
            f"k = {values['k']}. Using Gamma(n) = (n-1)!, "
            "Gamma(n+1/2)/sqrt(pi) = (2n)!/(4^n n!), "
            "B(n,m) = (n-1)!(m-1)!/(n+m-1)!, and (x)_k = "
            "x(x+1)...(x+k-1) with (x)_0 = 1, compute gamma_integer = Gamma(n), "
            "gamma_half_over_sqrt_pi, beta = B(n,m), and pochhammer = (x)_k. "
            "Return a JSON object with keys gamma_integer, "
            "gamma_half_over_sqrt_pi, beta, and pochhammer, using exact "
            "rational strings."
        )


@register_generator
class GammaBetaWordProblemGenerator(GammaBetaGenerator):
    generator_id = "msc33_gamma_beta_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A special-functions calculation needs four exact values. With "
            f"n = {values['n']} and m = {values['m']}, evaluate Gamma(n) "
            "and Gamma(n+1/2)/sqrt(pi), and evaluate the Beta function "
            f"B(n,m). Also, for x = {values['x']}, multiply the rising "
            f"factorial (x)_{values['k']} (the empty product is 1 when "
            "k = 0). Return JSON with keys gamma_integer, "
            "gamma_half_over_sqrt_pi, beta, and pochhammer."
        )


@register_generator
class NormedSpaceGenerator(L3SpecGenerator):
    generator_id = "msc46_normed_space_v1"
    verifier_id = "msc46_normed_space_verifier_v1"
    msc_codes = ("46B20",)
    msc_primary = "46"
    branch_name = "normed_spaces"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc46_normed_space_family"
    seed_scope = "msc46_normed_space_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        dimension_bound = min(8, 1 + difficulty // 2)
        dimension = rng.randint(1, dimension_bound)
        row_bound = min(8, 1 + difficulty // 2)
        column_bound = min(8, 1 + difficulty // 2)
        rows = rng.randint(1, row_bound)
        columns = rng.randint(1, column_bound)
        entry_bound = 2 + 2 * difficulty
        v = [rng.randint(-entry_bound, entry_bound) for _ in range(dimension)]
        w = [rng.randint(-entry_bound, entry_bound) for _ in range(dimension)]
        if not any(v):
            v[rng.randrange(dimension)] = 1
        if not any(w):
            w[rng.randrange(dimension)] = 1
        matrix = [
            [rng.randint(-entry_bound, entry_bound) for _ in range(columns)] for _ in range(rows)
        ]
        norm_1 = sum(abs(value) for value in v)
        norm_2_squared = sum(value * value for value in v)
        norm_infinity = max(abs(value) for value in v)
        matrix_norm_1 = max(
            sum(abs(matrix[row][column]) for row in range(rows)) for column in range(columns)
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
        spec = {
            "spec_version": 1,
            "task_type": "normed_space",
            "inputs": {"v": v, "w": w, "A": matrix},
            "answer_schema": {
                "kind": "json_object",
                "fields": [
                    "norm_1",
                    "norm_2_squared",
                    "norm_infinity",
                    "matrix_norm_1",
                    "matrix_norm_infinity",
                    "dual_pairing",
                    "holder_margin",
                    "holder_holds",
                ],
            },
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
        structure_key = (
            f"normed_space:v={tuple(v)}:w={tuple(w)}:A={tuple(tuple(row) for row in matrix)}"
        )
        return spec, json_answer(answer), steps, structure_key

    @staticmethod
    def _vector_text(values: list[int]) -> str:
        return "(" + ", ".join(str(value) for value in values) + ")"

    @staticmethod
    def _matrix_text(matrix: list[list[int]]) -> str:
        return json_answer(matrix)

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            f"Let v = {self._vector_text(values['v'])} and w = "
            f"{self._vector_text(values['w'])} be vectors in R^{len(values['v'])} "
            f"with the standard pairing, and let A = {self._matrix_text(values['A'])}. "
            "Compute ||v||_1, ||v||_2^2, ||v||_infinity, the induced operator "
            "norms ||A||_1 = max_j sum_i |a_ij| and ||A||_infinity = max_i "
            "sum_j |a_ij|, the dual pairing <v,w> = sum_i v_i w_i, and "
            "holder_margin = ||v||_1 ||w||_infinity - |<v,w>|. Set holder_holds "
            "exactly when holder_margin >= 0. Return a JSON object with keys "
            "norm_1, norm_2_squared, norm_infinity, matrix_norm_1, "
            "matrix_norm_infinity, dual_pairing, holder_margin, and holder_holds."
        )


@register_generator
class NormedSpaceWordProblemGenerator(NormedSpaceGenerator):
    generator_id = "msc46_normed_space_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        values = spec["inputs"]
        return (
            "A finite-dimensional normed-space exercise uses "
            f"v = {self._vector_text(values['v'])}, w = "
            f"{self._vector_text(values['w'])}, and the linear operator with "
            f"matrix A = {self._matrix_text(values['A'])}. Find the three "
            "standard vector norms of v (the squared Euclidean norm rather "
            "than its square root), both induced operator norms of A, and "
            "the exact dual pairing <v,w>. Then form "
            "holder_margin = ||v||_1 ||w||_infinity - |<v,w>| and report "
            "whether the Holder inequality holds. Return JSON with keys "
            "norm_1, norm_2_squared, norm_infinity, matrix_norm_1, "
            "matrix_norm_infinity, dual_pairing, holder_margin, and holder_holds."
        )
