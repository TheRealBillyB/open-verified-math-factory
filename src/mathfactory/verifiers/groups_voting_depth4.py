from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text, fraction_value, parse_bounded_fraction

_MAX_GROUP_ORDER = 24
_MAX_COEFFICIENT_PART = 10_000
_MAX_WORD_LENGTH = 400
_MAX_RANK = 8
_MAX_CANDIDATES = 8
_MAX_VOTERS = 64


def _normalize_exact(value: object) -> object:
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("number", Fraction(value))
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is not None:
            return ("number", parsed)
        return ("string", value)
    if isinstance(value, list):
        return ("list", tuple(_normalize_exact(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((key, _normalize_exact(item)) for key, item in value.items())),
        )
    raise CandidateParseError("answer contains a non-exact JSON value")


def _assert_exact_json_equal(candidate: object, expected: object, *, label: str) -> None:
    if _normalize_exact(candidate) != _normalize_exact(expected):
        raise CandidateParseError(f"{label} does not match")


class _NullSafeL3SpecVerifierBase(L3SpecVerifierBase):
    """L3 verifier that also supports exact JSON null in answers and steps."""

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        expected_answer, expected_steps = self.derive_solution(spec)
        candidate = parse_json_answer(candidate_answer)
        _assert_exact_json_equal(candidate, expected_answer, label="candidate answer")
        checks = ["answer_verified"]
        if steps:
            if isinstance(steps, str) or len(steps) != len(expected_steps):
                raise CandidateParseError("step count does not match the derivation")
            for index, (supplied, expected) in enumerate(zip(steps, expected_steps, strict=True)):
                try:
                    supplied_value = parse_json_answer(supplied)
                    expected_value = parse_json_answer(expected)
                except CandidateParseError as exc:
                    raise CandidateParseError(f"step {index} is not valid canonical JSON") from exc
                _assert_exact_json_equal(
                    supplied_value,
                    expected_value,
                    label=f"step {index}",
                )
            checks.extend(("steps_parsed", "steps_verified"))
            level = VerificationLevel.L3_STEPS_SYMBOLIC
        else:
            level = VerificationLevel.L2_ANSWER_SYMBOLIC
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=checks,
        )


def _require_inputs(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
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


def _bounded_integer(value: object, *, minimum: int, maximum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} is outside [{minimum},{maximum}]")
    return value


def _bounded_coefficient(value: object, *, label: str) -> Fraction:
    exact = fraction_value(value, label=label)
    if abs(exact.numerator) > _MAX_COEFFICIENT_PART:
        raise CandidateParseError(f"{label} numerator is too large")
    if not 1 <= exact.denominator <= _MAX_COEFFICIENT_PART:
        raise CandidateParseError(f"{label} denominator is out of bounds")
    return exact


def _parse_group_inputs(
    spec: Mapping[str, Any],
) -> tuple[int, list[Fraction], list[Fraction]]:
    inputs = _require_inputs(spec, "group_algebra")
    size = _bounded_integer(
        inputs.get("n"),
        minimum=2,
        maximum=_MAX_GROUP_ORDER,
        label="n",
    )
    parsed_lists = []
    for key in ("a", "b"):
        raw = inputs.get(key)
        if not isinstance(raw, list) or len(raw) != size:
            raise CandidateParseError(f"{key} must be a coefficient list of length n")
        parsed_lists.append(
            [
                _bounded_coefficient(value, label=f"{key}[{index}]")
                for index, value in enumerate(raw)
            ]
        )
    return size, parsed_lists[0], parsed_lists[1]


def _convolution(left: list[Fraction], right: list[Fraction]) -> list[Fraction]:
    size = len(left)
    product = [Fraction(0) for _ in range(size)]
    for left_index, left_value in enumerate(left):
        if not left_value:
            continue
        for right_index, right_value in enumerate(right):
            if right_value:
                product[(left_index + right_index) % size] += left_value * right_value
    return product


def _solve_convolution_inverse(values: list[Fraction]) -> list[Fraction] | None:
    size = len(values)
    augmented = [
        [values[(row - column) % size] for column in range(size)] + [Fraction(1 if row == 0 else 0)]
        for row in range(size)
    ]
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if augmented[row][column]),
            None,
        )
        if pivot is None:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [entry / pivot_value for entry in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(
                        augmented[row],
                        augmented[column],
                        strict=True,
                    )
                ]
    return [augmented[row][size] for row in range(size)]


def _texts(values: list[Fraction]) -> list[str]:
    return [fraction_text(value) for value in values]


@register_verifier
class GroupAlgebraVerifier(_NullSafeL3SpecVerifierBase):
    verifier_id = "msc16_group_algebra_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        size, a_values, b_values = _parse_group_inputs(spec)
        product = _convolution(a_values, b_values)
        augmentation_a = sum(a_values, Fraction(0))
        augmentation_b = sum(b_values, Fraction(0))
        trace_a = a_values[0]
        idempotent_a = _convolution(a_values, a_values) == a_values
        inverse_values = _solve_convolution_inverse(a_values)
        if inverse_values is not None:
            identity = [Fraction(0) for _ in range(size)]
            identity[0] = Fraction(1)
            if _convolution(a_values, inverse_values) != identity:
                raise CandidateParseError("computed inverse does not satisfy a*inverse = 1")
            if _convolution(inverse_values, a_values) != identity:
                raise CandidateParseError("computed inverse does not satisfy inverse*a = 1")
        inverse_a = None if inverse_values is None else _texts(inverse_values)
        answer = {
            "cyclic_product": _texts(product),
            "augmentation_a": fraction_text(augmentation_a),
            "augmentation_b": fraction_text(augmentation_b),
            "trace_a": fraction_text(trace_a),
            "idempotent_a": idempotent_a,
            "inverse_a": inverse_a,
        }
        steps = (
            step_text("convolution", cyclic_product=_texts(product)),
            step_text(
                "augmentation_trace",
                augmentation_a=fraction_text(augmentation_a),
                augmentation_b=fraction_text(augmentation_b),
                trace_a=fraction_text(trace_a),
            ),
            step_text(
                "idempotent_inverse",
                idempotent_a=idempotent_a,
                inverse_a=inverse_a,
            ),
        )
        return answer, steps


def _parse_word(value: object, *, rank: int, label: str) -> list[int]:
    if not isinstance(value, list):
        raise CandidateParseError(f"{label} must be a list of signed integers")
    if len(value) > _MAX_WORD_LENGTH:
        raise CandidateParseError(f"{label} is too long")
    word = []
    for index, letter in enumerate(value):
        if isinstance(letter, bool) or not isinstance(letter, int) or letter == 0:
            raise CandidateParseError(f"{label}[{index}] must be a nonzero integer")
        if abs(letter) > rank:
            raise CandidateParseError(f"{label}[{index}] uses an unknown generator")
        word.append(letter)
    return word


def _free_reduce(word: list[int]) -> list[int]:
    reduced: list[int] = []
    for letter in word:
        if reduced and reduced[-1] == -letter:
            reduced.pop()
        else:
            reduced.append(letter)
    return reduced


def _cyclic_reduce(word: list[int]) -> list[int]:
    reduced = _free_reduce(word)
    left = 0
    right = len(reduced) - 1
    while left < right and reduced[left] == -reduced[right]:
        left += 1
        right -= 1
    return reduced[left : right + 1]


def _inverse_word(word: list[int]) -> list[int]:
    return [-letter for letter in reversed(word)]


def _conjugate(first: list[int], second: list[int]) -> bool:
    first_cyclic = _cyclic_reduce(first)
    second_cyclic = _cyclic_reduce(second)
    if len(first_cyclic) != len(second_cyclic):
        return False
    if not first_cyclic:
        return True
    doubled = first_cyclic + first_cyclic
    return any(
        doubled[offset : offset + len(first_cyclic)] == second_cyclic
        for offset in range(len(first_cyclic))
    )


@register_verifier
class FreeGroupWordVerifier(_NullSafeL3SpecVerifierBase):
    verifier_id = "msc20_free_group_word_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "free_group_word")
        rank = _bounded_integer(
            inputs.get("rank"),
            minimum=1,
            maximum=_MAX_RANK,
            label="rank",
        )
        word = _parse_word(inputs.get("word"), rank=rank, label="word")
        second_word = _parse_word(
            inputs.get("second_word"),
            rank=rank,
            label="second_word",
        )
        reduced = _free_reduce(word)
        cyclic = _cyclic_reduce(word)
        inverse = _inverse_word(reduced)
        abelianization = [
            sum(1 for letter in word if letter == generator)
            - sum(1 for letter in word if letter == -generator)
            for generator in range(1, rank + 1)
        ]
        conjugate_to_second = _conjugate(word, second_word)
        answer = {
            "reduced_word": reduced,
            "cyclic_reduction": cyclic,
            "inverse_word": inverse,
            "abelianization": abelianization,
            "conjugate_to_second": conjugate_to_second,
        }
        steps = (
            step_text("free_reduction", reduced_word=reduced),
            step_text(
                "cyclic_reduction_inverse",
                cyclic_reduction=cyclic,
                inverse_word=inverse,
            ),
            step_text(
                "abelianization_conjugacy",
                abelianization=abelianization,
                conjugate_to_second=conjugate_to_second,
            ),
        )
        return answer, steps


def _parse_candidates(value: object) -> list[str]:
    if not isinstance(value, list):
        raise CandidateParseError("candidates must be a list of distinct names")
    if not 2 <= len(value) <= _MAX_CANDIDATES:
        raise CandidateParseError("candidate count is out of bounds")
    candidates = []
    seen = set()
    for index, candidate in enumerate(value):
        if not isinstance(candidate, str) or not candidate.strip():
            raise CandidateParseError(f"candidates[{index}] must be a nonempty string")
        if len(candidate) > 32 or any(ord(character) < 32 for character in candidate):
            raise CandidateParseError(f"candidates[{index}] is not a safe short name")
        if candidate in seen:
            raise CandidateParseError("candidate names must be distinct")
        seen.add(candidate)
        candidates.append(candidate)
    return candidates


def _parse_ballots(
    value: object,
    candidates: list[str],
) -> list[list[int]]:
    if not isinstance(value, list) or not value:
        raise CandidateParseError("ballots must be a nonempty list of rankings")
    if len(value) > _MAX_VOTERS:
        raise CandidateParseError("too many ballots")
    candidate_count = len(candidates)
    index_by_name = {candidate: index for index, candidate in enumerate(candidates)}
    ballots = []
    for ballot_index, ranking in enumerate(value):
        if not isinstance(ranking, list) or len(ranking) != candidate_count:
            raise CandidateParseError(
                f"ballots[{ballot_index}] must rank every candidate exactly once"
            )
        if all(isinstance(entry, int) and not isinstance(entry, bool) for entry in ranking):
            if sorted(ranking) != list(range(candidate_count)):
                raise CandidateParseError(
                    f"ballots[{ballot_index}] is not a strict complete ranking"
                )
            ballots.append(list(ranking))
            continue
        if all(isinstance(entry, str) for entry in ranking):
            if any(entry not in index_by_name for entry in ranking):
                raise CandidateParseError(f"ballots[{ballot_index}] names an unknown candidate")
            indices = [index_by_name[entry] for entry in ranking]
            if sorted(indices) != list(range(candidate_count)):
                raise CandidateParseError(
                    f"ballots[{ballot_index}] is not a strict complete ranking"
                )
            ballots.append(indices)
            continue
        raise CandidateParseError(
            f"ballots[{ballot_index}] must use either indices or candidate names"
        )
    return ballots


def _pairwise_margins(
    candidate_count: int,
    ballots: list[list[int]],
) -> list[list[int]]:
    margins = [[0 for _ in range(candidate_count)] for _ in range(candidate_count)]
    for first in range(candidate_count):
        for second in range(first + 1, candidate_count):
            margin = 0
            for ballot in ballots:
                if ballot.index(first) < ballot.index(second):
                    margin += 1
                else:
                    margin -= 1
            margins[first][second] = margin
            margins[second][first] = -margin
    return margins


def _borda_scores(candidate_count: int, ballots: list[list[int]]) -> list[int]:
    scores = [0 for _ in range(candidate_count)]
    for ballot in ballots:
        for rank, candidate in enumerate(ballot):
            scores[candidate] += candidate_count - 1 - rank
    return scores


def _copeland_scores(margins: list[list[int]]) -> list[str]:
    scores = []
    for first in range(len(margins)):
        score = Fraction(0)
        for second in range(len(margins)):
            if first == second:
                continue
            if margins[first][second] > 0:
                score += 1
            elif margins[first][second] == 0:
                score += Fraction(1, 2)
        scores.append(fraction_text(score))
    return scores


def _condorcet_winner(candidates: list[str], margins: list[list[int]]) -> str | None:
    for first in range(len(candidates)):
        if all(margins[first][second] > 0 for second in range(len(candidates)) if first != second):
            return candidates[first]
    return None


@register_verifier
class VotingTheoryVerifier(_NullSafeL3SpecVerifierBase):
    verifier_id = "msc91_voting_theory_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _require_inputs(spec, "voting_theory")
        candidates = _parse_candidates(inputs.get("candidates"))
        ballots = _parse_ballots(inputs.get("ballots"), candidates)
        margins = _pairwise_margins(len(candidates), ballots)
        borda = _borda_scores(len(candidates), ballots)
        copeland = _copeland_scores(margins)
        condorcet = _condorcet_winner(candidates, margins)
        answer = {
            "pairwise_margins": margins,
            "borda_scores": borda,
            "copeland_scores": copeland,
            "condorcet_winner": condorcet,
        }
        steps = (
            step_text("pairwise_margins", pairwise_margins=margins),
            step_text(
                "borda_copeland",
                borda_scores=borda,
                copeland_scores=copeland,
            ),
            step_text("condorcet_winner", condorcet_winner=condorcet),
        )
        return answer, steps
