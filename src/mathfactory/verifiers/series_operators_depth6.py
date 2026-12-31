from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value

_MAX_PERIOD_LENGTH = 16
_MAX_N_TERMS = 64
_MAX_PERIOD_NUMERATOR = 1_000_000
_MAX_PERIOD_DENOMINATOR = 10_000

_MAX_FOURIER_TERMS = 24
_MAX_FOURIER_MODE = 8
_MAX_FOURIER_NUMERATOR = 100_000
_MAX_FOURIER_DENOMINATOR = 10_000

_MAX_OPERATOR_DIMENSION = 4
_MAX_OPERATOR_VECTORS = 8
_MAX_OPERATOR_NUMERATOR = 1_000_000
_MAX_OPERATOR_DENOMINATOR = 10_000


def _require_spec(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    spec_version = spec.get("spec_version")
    if isinstance(spec_version, bool) or spec_version != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


def _integer(
    value: object,
    *,
    label: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum},{maximum}]")
    return value


def _fraction(
    value: object,
    *,
    label: str,
    numerator_bound: int,
    denominator_bound: int,
) -> Fraction:
    parsed = fraction_value(value, label=label)
    if abs(parsed.numerator) > numerator_bound:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= parsed.denominator <= denominator_bound:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    return parsed


def _text(value: Fraction) -> str:
    return fraction_text(value)


def _matrix_text(matrix: list[list[Fraction]]) -> list[list[str]]:
    return [[_text(value) for value in row] for row in matrix]


# ---------------------------------------------------------------------------
# 40C05: Cesaro summability of periodic sequences
# ---------------------------------------------------------------------------


@register_verifier
class CesaroSummabilityVerifier(L3SpecVerifierBase):
    verifier_id = "msc40_cesaro_mean_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "cesaro_summability")
        raw_period = inputs.get("period_values")
        if not isinstance(raw_period, list) or not 1 <= len(raw_period) <= _MAX_PERIOD_LENGTH:
            raise CandidateParseError("period_values must be a bounded nonempty list")
        period = [
            _fraction(
                value,
                label=f"period_values[{index}]",
                numerator_bound=_MAX_PERIOD_NUMERATOR,
                denominator_bound=_MAX_PERIOD_DENOMINATOR,
            )
            for index, value in enumerate(raw_period)
        ]
        n_terms = _integer(
            inputs.get("n_terms"),
            label="n_terms",
            minimum=1,
            maximum=_MAX_N_TERMS,
        )
        period_length = len(period)
        if sum(period, Fraction(0)) != 0:
            raise CandidateParseError("period_values must sum to zero")
        if not any(period):
            raise CandidateParseError("period_values must not all be zero")

        sequence_terms = [period[index % period_length] for index in range(n_terms)]
        partial_sums: list[Fraction] = []
        running = Fraction(0)
        for index in range(n_terms + 1):
            running += period[index % period_length]
            partial_sums.append(running)
        cesaro_means: list[Fraction] = []
        cumulative = Fraction(0)
        for index, partial in enumerate(partial_sums):
            cumulative += partial
            cesaro_means.append(cumulative / (index + 1))
        cesaro_limit = sum(partial_sums[:period_length], Fraction(0)) / period_length
        limit_text = _text(cesaro_limit)
        limit_identity = f"lim sigma_n = {limit_text}"
        answer = {
            "sequence_terms": [_text(value) for value in sequence_terms],
            "partial_sums": [_text(value) for value in partial_sums],
            "cesaro_means": [_text(value) for value in cesaro_means],
            "cesaro_limit": limit_text,
            "limit_identity": limit_identity,
        }
        steps = (
            step_text("partial_sums", partial_sums=answer["partial_sums"]),
            step_text("cesaro_averages", cesaro_means=answer["cesaro_means"]),
            step_text(
                "periodic_limit",
                cesaro_limit=limit_text,
                limit_identity=limit_identity,
            ),
        )
        return answer, steps


# ---------------------------------------------------------------------------
# 42B05: two-dimensional real trigonometric Fourier series
# ---------------------------------------------------------------------------

Mode = tuple[int, int]
Term = tuple[Fraction, Mode]


def _parse_fourier_terms(value: object, *, label: str) -> list[Term]:
    if not isinstance(value, list) or len(value) > _MAX_FOURIER_TERMS:
        raise CandidateParseError(f"{label} must be a bounded term list")
    terms: list[Term] = []
    for index, raw_term in enumerate(value):
        if not isinstance(raw_term, list) or len(raw_term) != 2:
            raise CandidateParseError(f"{label}[{index}] must be [coefficient, [m,n]]")
        coefficient = _fraction(
            raw_term[0],
            label=f"{label}[{index}] coefficient",
            numerator_bound=_MAX_FOURIER_NUMERATOR,
            denominator_bound=_MAX_FOURIER_DENOMINATOR,
        )
        raw_mode = raw_term[1]
        if not isinstance(raw_mode, list) or len(raw_mode) != 2:
            raise CandidateParseError(f"{label}[{index}] mode must be an integer pair")
        mode = (
            _integer(
                raw_mode[0],
                label=f"{label}[{index}] m",
                minimum=-_MAX_FOURIER_MODE,
                maximum=_MAX_FOURIER_MODE,
            ),
            _integer(
                raw_mode[1],
                label=f"{label}[{index}] n",
                minimum=-_MAX_FOURIER_MODE,
                maximum=_MAX_FOURIER_MODE,
            ),
        )
        terms.append((coefficient, mode))
    return terms


def _canonical_terms(terms: list[Term]) -> dict[Mode, Fraction]:
    combined: dict[Mode, Fraction] = {}
    for coefficient, mode in terms:
        combined[mode] = combined.get(mode, Fraction(0)) + coefficient
    return {mode: coefficient for mode, coefficient in combined.items() if coefficient}


def _terms_json(combined: Mapping[Mode, Fraction]) -> list[list[object]]:
    return [[_text(combined[mode]), [mode[0], mode[1]]] for mode in sorted(combined)]


@register_verifier
class FourierSeries2DVerifier(L3SpecVerifierBase):
    verifier_id = "msc42_fourier_series_2d_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "fourier_series_2d")
        terms_f = _parse_fourier_terms(inputs.get("terms_f"), label="terms_f")
        terms_g = _parse_fourier_terms(inputs.get("terms_g"), label="terms_g")
        canonical_f = _canonical_terms(terms_f)
        canonical_g = _canonical_terms(terms_g)
        coefficients_f = _terms_json(canonical_f)
        coefficients_g = _terms_json(canonical_g)

        # Independent direct orthogonality sums: only equal integer index pairs
        # survive the normalized integral against the orthonormal trig basis.
        direct_inner = sum(
            (
                coefficient_f * coefficient_g
                for coefficient_f, mode_f in terms_f
                for coefficient_g, mode_g in terms_g
                if mode_f == mode_g
            ),
            Fraction(0),
        )
        direct_energy_f = sum(
            (
                coefficient_f * coefficient_other
                for coefficient_f, mode_f in terms_f
                for coefficient_other, mode_other in terms_f
                if mode_f == mode_other
            ),
            Fraction(0),
        )
        direct_energy_g = sum(
            (
                coefficient_g * coefficient_other
                for coefficient_g, mode_g in terms_g
                for coefficient_other, mode_other in terms_g
                if mode_g == mode_other
            ),
            Fraction(0),
        )

        shared_modes = sorted(set(canonical_f) & set(canonical_g))
        inner_product = sum(
            (canonical_f[mode] * canonical_g[mode] for mode in shared_modes),
            Fraction(0),
        )
        energy_f = sum(
            (coefficient * coefficient for coefficient in canonical_f.values()),
            Fraction(0),
        )
        energy_g = sum(
            (coefficient * coefficient for coefficient in canonical_g.values()),
            Fraction(0),
        )
        if (direct_inner, direct_energy_f, direct_energy_g) != (
            inner_product,
            energy_f,
            energy_g,
        ):
            raise CandidateParseError("orthogonality sums disagree with canonical data")
        parseval_holds = direct_energy_f == energy_f
        answer = {
            "coefficients_f": coefficients_f,
            "coefficients_g": coefficients_g,
            "inner_product": _text(inner_product),
            "energy_f": _text(energy_f),
            "energy_g": _text(energy_g),
            "parseval_energy": _text(energy_f),
            "parseval_holds": parseval_holds,
        }
        steps = (
            step_text(
                "canonical_modes",
                coefficients_f=coefficients_f,
                coefficients_g=coefficients_g,
            ),
            step_text(
                "normalized_inner_product",
                inner_product=_text(inner_product),
            ),
            step_text(
                "parseval_energy",
                energy_f=_text(energy_f),
                energy_g=_text(energy_g),
                parseval_energy=_text(energy_f),
                parseval_holds=parseval_holds,
            ),
        )
        return answer, steps


# ---------------------------------------------------------------------------
# 47B15: special linear operators (adjoints, normality, projections)
# ---------------------------------------------------------------------------

Matrix = list[list[Fraction]]


def _parse_matrix(value: object, *, label: str) -> Matrix:
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_OPERATOR_DIMENSION:
        raise CandidateParseError(f"{label} must be a bounded square matrix")
    size = len(value)
    matrix: Matrix = []
    for row_index, raw_row in enumerate(value):
        if not isinstance(raw_row, list) or len(raw_row) != size:
            raise CandidateParseError(f"{label}[{row_index}] must have {size} entries")
        matrix.append(
            [
                _fraction(
                    entry,
                    label=f"{label}[{row_index}][{column_index}]",
                    numerator_bound=_MAX_OPERATOR_NUMERATOR,
                    denominator_bound=_MAX_OPERATOR_DENOMINATOR,
                )
                for column_index, entry in enumerate(raw_row)
            ]
        )
    return matrix


def _transpose(matrix: Matrix) -> Matrix:
    size = len(matrix)
    return [[matrix[column][row] for column in range(size)] for row in range(size)]


def _matmul(left: Matrix, right: Matrix) -> Matrix:
    size = len(left)
    return [
        [
            sum((left[row][k] * right[k][column] for k in range(size)), Fraction(0))
            for column in range(size)
        ]
        for row in range(size)
    ]


def _combine(left: Matrix, right: Matrix, scale: Fraction) -> Matrix:
    size = len(left)
    return [
        [left[row][column] + scale * right[row][column] for column in range(size)]
        for row in range(size)
    ]


def _is_zero(matrix: Matrix) -> bool:
    return all(value == 0 for row in matrix for value in row)


@register_verifier
class LinearOperatorVerifier(L3SpecVerifierBase):
    verifier_id = "msc47_linear_operator_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_spec(spec, "special_linear_operator")
        a_matrix = _parse_matrix(inputs.get("A"), label="A")
        p_matrix = _parse_matrix(inputs.get("P"), label="P")
        size = len(a_matrix)
        if len(p_matrix) != size:
            raise CandidateParseError("A and P must have the same dimension")
        raw_vectors = inputs.get("test_vectors")
        if not isinstance(raw_vectors, list) or len(raw_vectors) > _MAX_OPERATOR_VECTORS:
            raise CandidateParseError("test_vectors must be a bounded vector list")
        test_vectors: list[list[Fraction]] = []
        for vector_index, raw_vector in enumerate(raw_vectors):
            if not isinstance(raw_vector, list) or len(raw_vector) != size:
                raise CandidateParseError(f"test_vectors[{vector_index}] must have {size} entries")
            test_vectors.append(
                [
                    _fraction(
                        value,
                        label=f"test_vectors[{vector_index}][{index}]",
                        numerator_bound=_MAX_OPERATOR_NUMERATOR,
                        denominator_bound=_MAX_OPERATOR_DENOMINATOR,
                    )
                    for index, value in enumerate(raw_vector)
                ]
            )

        adjoint = _transpose(a_matrix)
        a_transpose = adjoint
        commutator = _combine(
            _matmul(a_matrix, a_transpose),
            _matmul(a_transpose, a_matrix),
            Fraction(-1),
        )
        normal = _is_zero(commutator)
        idempotent_defect = _combine(
            _matmul(p_matrix, p_matrix),
            p_matrix,
            Fraction(-1),
        )
        symmetry_defect = _combine(
            p_matrix,
            _transpose(p_matrix),
            Fraction(-1),
        )
        is_orthogonal_projection = _is_zero(idempotent_defect) and _is_zero(symmetry_defect)
        projected_vectors = [
            [
                sum((p_matrix[row][k] * vector[k] for k in range(size)), Fraction(0))
                for row in range(size)
            ]
            for vector in test_vectors
        ]
        answer = {
            "adjoint_A": _matrix_text(adjoint),
            "commutator": _matrix_text(commutator),
            "normal": normal,
            "idempotent_defect": _matrix_text(idempotent_defect),
            "symmetry_defect": _matrix_text(symmetry_defect),
            "is_orthogonal_projection": is_orthogonal_projection,
            "projected_vectors": [
                [_text(value) for value in vector] for vector in projected_vectors
            ],
        }
        steps = (
            step_text(
                "adjoint_commutator_normal",
                adjoint_A=answer["adjoint_A"],
                commutator=answer["commutator"],
                normal=normal,
            ),
            step_text(
                "projection_defects",
                idempotent_defect=answer["idempotent_defect"],
                symmetry_defect=answer["symmetry_defect"],
                is_orthogonal_projection=is_orthogonal_projection,
            ),
            step_text(
                "projected_vectors",
                projected_vectors=answer["projected_vectors"],
            ),
        )
        return answer, steps


CesaroMeanVerifier = CesaroSummabilityVerifier
FourierSeries2dVerifier = FourierSeries2DVerifier

__all__ = [
    "CesaroMeanVerifier",
    "CesaroSummabilityVerifier",
    "FourierSeries2DVerifier",
    "FourierSeries2dVerifier",
    "LinearOperatorVerifier",
]
