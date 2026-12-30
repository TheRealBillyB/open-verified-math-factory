from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_GROUP_ALGEBRA_MAX_N = 16
_FREE_GROUP_MAX_RANK = 6
_VOTING_NAME_POOL = (
    "Alice",
    "Bao",
    "Carla",
    "Dmitri",
    "Elena",
    "Farid",
    "Grace",
    "Hugo",
    "Ines",
    "Jonas",
    "Kira",
    "Luis",
)

_GROUP_ALGEBRA_OUTPUT = (
    "Return a JSON object with exactly the keys cyclic_product, augmentation_a, "
    "augmentation_b, trace_a, idempotent_a, and inverse_a. cyclic_product is the "
    "length-n coefficient list of a*b under cyclic convolution, written as "
    "canonical rational strings. augmentation_a and augmentation_b are the "
    "sums of the coefficients of a and b, and trace_a is a_0, the coefficient "
    "of the identity. idempotent_a is true exactly when a*a = a. inverse_a is "
    "the length-n coefficient list of an element c with a*c = c*a = 1 when such "
    "an element exists, and null otherwise."
)

_FREE_GROUP_OUTPUT = (
    "Return a JSON object with exactly the keys reduced_word, cyclic_reduction, "
    "inverse_word, abelianization, and conjugate_to_second. reduced_word is the "
    "freely reduced signed-integer form of w, and cyclic_reduction is obtained "
    "by repeatedly cancelling the first and last letters when they are "
    "inverses. inverse_word is the freely reduced form of the inverse of w. "
    "abelianization is the length-k list of exponent sums of w on x_1,...,x_k. "
    "conjugate_to_second is true exactly when w and v are conjugate in the free "
    "group; equivalently, when their cyclic reductions agree up to a rotation. "
    "Use the signed-integer encoding in every word answer."
)

_VOTING_OUTPUT = (
    "Return a JSON object with exactly the keys pairwise_margins, borda_scores, "
    "copeland_scores, and condorcet_winner. Candidates are indexed in the order "
    "stated above. pairwise_margins is the m by m integer matrix whose (i,j) "
    "entry is the number of voters preferring candidate i to candidate j minus "
    "the number preferring j to i. borda_scores gives each candidate m-1-r "
    "points for a ballot on which that candidate has zero-based rank r, summed "
    "over all ballots. copeland_scores gives each candidate one point for every "
    "opponent beaten head-to-head and one half point for every head-to-head "
    "tie, written as canonical rational strings. condorcet_winner is the name "
    "of the candidate who beats every other candidate head-to-head, or null if "
    "there is no such candidate."
)


def _coefficient_input(value: Fraction) -> int | str:
    if value.denominator == 1:
        return value.numerator
    return fraction_text(value)


def _coefficient_values(values: list[int | str]) -> list[Fraction]:
    return [Fraction(value) for value in values]


def _coefficient_text(values: list[int | str]) -> str:
    return "(" + ", ".join(str(value) for value in values) + ")"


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


def _circulant_inverse(
    values: list[Fraction],
) -> list[Fraction] | None:
    size = len(values)
    matrix = [
        [values[(row - column) % size] for column in range(size)] + [Fraction(1 if row == 0 else 0)]
        for row in range(size)
    ]
    for column in range(size):
        pivot = next(
            (row for row in range(column, size) if matrix[row][column]),
            None,
        )
        if pivot is None:
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        pivot_value = matrix[column][column]
        matrix[column] = [entry / pivot_value for entry in matrix[column]]
        for row in range(size):
            if row == column:
                continue
            factor = matrix[row][column]
            if factor:
                matrix[row] = [
                    entry - factor * pivot_entry
                    for entry, pivot_entry in zip(matrix[row], matrix[column], strict=True)
                ]
    return [matrix[row][size] for row in range(size)]


def _divisors(value: int) -> list[int]:
    return [divisor for divisor in range(1, value + 1) if value % divisor == 0]


def _random_rational(rng: random.Random, bound: int) -> Fraction:
    numerator = rng.randint(-bound, bound)
    denominator = rng.choice((1, 1, 1, 2, 3, 4))
    return Fraction(numerator, denominator)


def _invertible_coefficients(rng: random.Random, size: int, bound: int) -> list[Fraction]:
    sign = rng.choice((-1, 1))
    magnitude = size + rng.randint(0, bound)
    remaining = magnitude - 1
    others = [0 for _ in range(size - 1)]
    for _ in range(remaining):
        others[rng.randrange(size - 1)] += 1
    return [Fraction(sign * magnitude)] + [Fraction(-sign * value) for value in others]


def _noninvertible_coefficients(rng: random.Random, size: int) -> list[Fraction]:
    if rng.random() < 0.4:
        return [Fraction(0) for _ in range(size)]
    shift = rng.randint(1, size - 1)
    values = [Fraction(0) for _ in range(size)]
    values[0] = Fraction(1)
    values[shift] = Fraction(-1)
    return values


def _idempotent_coefficients(rng: random.Random, size: int) -> list[Fraction]:
    subgroup_step = rng.choice(_divisors(size))
    subgroup_size = size // subgroup_step
    weight = Fraction(1, subgroup_size)
    return [weight if index % subgroup_step == 0 else Fraction(0) for index in range(size)]


def _group_algebra_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    max_size = min(_GROUP_ALGEBRA_MAX_N, 6 + difficulty)
    size = rng.randint(2, max_size)
    bound = 2 + difficulty
    roll = rng.random()
    if roll < 0.55:
        a_values = _invertible_coefficients(rng, size, bound)
    elif roll < 0.75:
        a_values = _noninvertible_coefficients(rng, size)
    elif roll < 0.90:
        a_values = _idempotent_coefficients(rng, size)
    else:
        a_values = [_random_rational(rng, bound) for _ in range(size)]
    b_values = [_random_rational(rng, bound) for _ in range(size)]
    a_inputs = [_coefficient_input(value) for value in a_values]
    b_inputs = [_coefficient_input(value) for value in b_values]

    product = _convolution(a_values, b_values)
    augmentation_a = sum(a_values, Fraction(0))
    augmentation_b = sum(b_values, Fraction(0))
    trace_a = a_values[0]
    idempotent_a = _convolution(a_values, a_values) == a_values
    inverse_values = _circulant_inverse(a_values)
    inverse_a = (
        None if inverse_values is None else [fraction_text(value) for value in inverse_values]
    )
    answer = {
        "cyclic_product": [fraction_text(value) for value in product],
        "augmentation_a": fraction_text(augmentation_a),
        "augmentation_b": fraction_text(augmentation_b),
        "trace_a": fraction_text(trace_a),
        "idempotent_a": idempotent_a,
        "inverse_a": inverse_a,
    }
    spec = {
        "spec_version": 1,
        "task_type": "group_algebra",
        "inputs": {"n": size, "a": a_inputs, "b": b_inputs},
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "cyclic_product",
                "augmentation_a",
                "augmentation_b",
                "trace_a",
                "idempotent_a",
                "inverse_a",
            ],
        },
    }
    steps = (
        step_text(
            "convolution",
            cyclic_product=[fraction_text(value) for value in product],
        ),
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
    structure_key = f"group_algebra:n={size}:a={json_answer(a_inputs)}:b={json_answer(b_inputs)}"
    return spec, json_answer(answer), steps, structure_key


def _free_letters(rank: int) -> tuple[int, ...]:
    return tuple(value for value in range(-rank, rank + 1) if value)


def _random_word(rng: random.Random, rank: int, max_length: int) -> list[int]:
    letters = _free_letters(rank)
    return [rng.choice(letters) for _ in range(rng.randint(0, max_length))]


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


def _rotations(word: list[int]) -> list[list[int]]:
    return [word[index:] + word[:index] for index in range(len(word))]


def _conjugate(first: list[int], second: list[int]) -> bool:
    first_cyclic = _cyclic_reduce(first)
    second_cyclic = _cyclic_reduce(second)
    if len(first_cyclic) != len(second_cyclic):
        return False
    if not first_cyclic:
        return True
    return second_cyclic in _rotations(first_cyclic)


def _word_text(word: list[int]) -> str:
    if not word:
        return "1"
    return "*".join(f"x{abs(letter)}" if letter > 0 else f"x{abs(letter)}^-1" for letter in word)


def _generator_names(rank: int) -> str:
    if rank == 1:
        return "x1"
    return ", ".join(f"x{index}" for index in range(1, rank + 1))


def _free_group_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    max_rank = min(_FREE_GROUP_MAX_RANK, 2 + difficulty // 2)
    rank = rng.randint(1, max_rank)
    max_length = 4 + 2 * difficulty
    word = _random_word(rng, rank, max_length)
    if rng.random() < 0.35:
        position = rng.randint(0, len(word))
        letter = rng.choice(_free_letters(rank))
        word = word[:position] + [letter, -letter] + word[position:]
    reduced = _free_reduce(word)
    cyclic = _cyclic_reduce(word)
    mode_roll = rng.random()
    if mode_roll < 0.34:
        conjugator = _random_word(rng, rank, max(1, max_length // 3))
        second_word = conjugator + reduced + _inverse_word(conjugator)
    elif mode_roll < 0.67:
        rotations = _rotations(cyclic)
        second_word = list(rng.choice(rotations)) if rotations else []
    else:
        marker = rng.choice((1, -1))
        second_word = reduced + [marker]
    abelianization = [
        sum(1 for letter in word if letter == generator)
        - sum(1 for letter in word if letter == -generator)
        for generator in range(1, rank + 1)
    ]
    conjugate_to_second = _conjugate(word, second_word)
    answer = {
        "reduced_word": reduced,
        "cyclic_reduction": cyclic,
        "inverse_word": _inverse_word(reduced),
        "abelianization": abelianization,
        "conjugate_to_second": conjugate_to_second,
    }
    spec = {
        "spec_version": 1,
        "task_type": "free_group_word",
        "inputs": {
            "rank": rank,
            "word": word,
            "second_word": second_word,
        },
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "reduced_word",
                "cyclic_reduction",
                "inverse_word",
                "abelianization",
                "conjugate_to_second",
            ],
        },
    }
    steps = (
        step_text("free_reduction", reduced_word=reduced),
        step_text(
            "cyclic_reduction_inverse",
            cyclic_reduction=cyclic,
            inverse_word=_inverse_word(reduced),
        ),
        step_text(
            "abelianization_conjugacy",
            abelianization=abelianization,
            conjugate_to_second=conjugate_to_second,
        ),
    )
    structure_key = (
        f"free_group_word:rank={rank}:word={json_answer(word)}:"
        f"second_word={json_answer(second_word)}"
    )
    return spec, json_answer(answer), steps, structure_key


def _random_ranking(rng: random.Random, candidate_count: int) -> list[int]:
    ranking = list(range(candidate_count))
    rng.shuffle(ranking)
    return ranking


def _ranked_with_top(
    rng: random.Random,
    top: list[int],
    remaining: list[int],
) -> list[int]:
    tail = list(remaining)
    rng.shuffle(tail)
    return [*top, *tail]


def _voting_ballots(
    rng: random.Random,
    difficulty: int,
    candidate_count: int,
) -> list[list[int]]:
    max_voters = 5 + difficulty
    mode_roll = rng.random()
    if mode_roll < 0.28:
        voter_count = rng.randint(3, max_voters)
        winner = rng.randrange(candidate_count)
        majority = voter_count // 2 + 1
        ballots = []
        for index in range(voter_count):
            if index < majority:
                others = [value for value in range(candidate_count) if value != winner]
                ballots.append(_ranked_with_top(rng, [winner], others))
            else:
                ballots.append(_random_ranking(rng, candidate_count))
        rng.shuffle(ballots)
        return ballots
    if mode_roll < 0.52:
        group_count = rng.randint(1, max(1, max_voters // 3))
        top_cycle = rng.sample(range(candidate_count), 3)
        remaining = [value for value in range(candidate_count) if value not in top_cycle]
        a, b, c = top_cycle
        ballots = []
        for _ in range(group_count):
            ballots.append(_ranked_with_top(rng, [a, b, c], remaining))
            ballots.append(_ranked_with_top(rng, [b, c, a], remaining))
            ballots.append(_ranked_with_top(rng, [c, a, b], remaining))
        rng.shuffle(ballots)
        return ballots
    if mode_roll < 0.70:
        pair_count = rng.randint(1, max(1, max_voters // 2))
        ballots = []
        for _ in range(pair_count):
            ranking = _random_ranking(rng, candidate_count)
            ballots.append(ranking)
            ballots.append(list(reversed(ranking)))
        rng.shuffle(ballots)
        return ballots
    voter_count = rng.randint(2, max_voters)
    return [_random_ranking(rng, candidate_count) for _ in range(voter_count)]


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


def _voting_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    max_candidates = 3 + min(3, difficulty // 3)
    candidate_count = rng.randint(3, max_candidates)
    candidates = rng.sample(list(_VOTING_NAME_POOL), candidate_count)
    ballots = _voting_ballots(rng, difficulty, candidate_count)
    margins = _pairwise_margins(candidate_count, ballots)
    borda = _borda_scores(candidate_count, ballots)
    copeland = _copeland_scores(margins)
    condorcet = _condorcet_winner(candidates, margins)
    answer = {
        "pairwise_margins": margins,
        "borda_scores": borda,
        "copeland_scores": copeland,
        "condorcet_winner": condorcet,
    }
    spec = {
        "spec_version": 1,
        "task_type": "voting_theory",
        "inputs": {"candidates": candidates, "ballots": ballots},
        "answer_schema": {
            "kind": "json_object",
            "fields": [
                "pairwise_margins",
                "borda_scores",
                "copeland_scores",
                "condorcet_winner",
            ],
        },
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
    structure_key = (
        f"voting_theory:candidates={json_answer(candidates)}:ballots={json_answer(ballots)}"
    )
    return spec, json_answer(answer), steps, structure_key


def _ranking_text(ranking: list[int], candidates: list[str]) -> str:
    return " > ".join(candidates[index] for index in ranking)


def _group_algebra_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    size = values["n"]
    return (
        f"Let Q[C_{size}] be the rational group algebra of the cyclic group "
        f"C_{size} = <g>, and write a = sum_i a_i g^i and b = sum_i b_i g^i. "
        f"The coefficient lists are a = {_coefficient_text(values['a'])} and "
        f"b = {_coefficient_text(values['b'])}. Multiplication is cyclic "
        "convolution, (a*b)_k = sum_{i+j = k mod n} a_i b_j. The augmentation "
        "is epsilon(a) = sum_i a_i, and the trace is tau(a) = a_0, the "
        "coefficient of the identity. Compute the requested convolution, "
        f"augmentation, trace, idempotence, and inverse data. {_GROUP_ALGEBRA_OUTPUT}"
    )


def _group_algebra_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    size = values["n"]
    return (
        f"Two circular signal patterns have {size} equally spaced taps. Pattern "
        f"A has tap strengths {_coefficient_text(values['a'])}, and pattern B "
        f"has tap strengths {_coefficient_text(values['b'])}. When the patterns "
        "are combined, tap k of the product receives the sum of a_i b_j over all "
        "i+j congruent to k modulo "
        f"{size}. For this cyclic signal audit, report the combined pattern, the "
        "total strength of each input, the identity-tap strength of A, whether "
        f"combining A with itself leaves A unchanged, and any inverse pattern. "
        f"{_GROUP_ALGEBRA_OUTPUT}"
    )


def _free_group_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    rank = values["rank"]
    return (
        f"Let F_{rank} = <{_generator_names(rank)}> be the free group of rank "
        f"{rank}. Encode x_i by the positive integer i and x_i^-1 by -i. The two "
        f"words are w = {_word_text(values['word'])} and "
        f"v = {_word_text(values['second_word'])}. {_FREE_GROUP_OUTPUT}"
    )


def _free_group_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    rank = values["rank"]
    noun = "type" if rank == 1 else "types"
    return (
        f"A robot has {rank} reversible instruction {noun} {_generator_names(rank)}. "
        "A positive instruction x_i performs move i, while x_i^-1 undoes it. "
        "The first instruction script is w = "
        f"{_word_text(values['word'])}, and the second script is v = "
        f"{_word_text(values['second_word'])}. Simplify the scripts, form the "
        "inverse script, tally the net exponent of each instruction, and decide "
        f"whether one script can be obtained from the other by conjugation. "
        f"{_FREE_GROUP_OUTPUT}"
    )


def _voting_symbolic(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    candidates = values["candidates"]
    ballots = values["ballots"]
    ranking_lines = " ".join(
        f"Voter {index + 1}: {_ranking_text(ballot, candidates)}."
        for index, ballot in enumerate(ballots)
    )
    candidate_order = ", ".join(candidates)
    return (
        f"Consider a complete strict preference profile with candidates "
        f"{candidate_order}, listed in that index order, and {len(ballots)} "
        f"voters. {ranking_lines} Compute the pairwise margins, Borda scores, "
        f"Copeland scores, and Condorcet winner. {_VOTING_OUTPUT}"
    )


def _voting_word(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    candidates = values["candidates"]
    ballots = values["ballots"]
    ranking_lines = " ".join(
        f"Voter {index + 1}: {_ranking_text(ballot, candidates)}."
        for index, ballot in enumerate(ballots)
    )
    candidate_order = ", ".join(candidates)
    return (
        f"A committee election has {len(ballots)} voters choosing among "
        f"{candidate_order}. Every ballot ranks all candidates from most "
        f"preferred to least preferred, with no ties or omissions. "
        f"{ranking_lines} Use the stated candidate order when indexing any "
        f"table, and summarize the election with the requested social-choice "
        f"measures. {_VOTING_OUTPUT}"
    )


@register_generator
class GroupAlgebraGenerator(L3SpecGenerator):
    generator_id = "msc16_group_algebra_v1"
    verifier_id = "msc16_group_algebra_verifier_v1"
    msc_codes = ("16S34",)
    msc_primary = "16"
    branch_name = "group_algebra"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc16_group_algebra_family"
    seed_scope = "msc16_group_algebra_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _group_algebra_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _group_algebra_symbolic(spec)


@register_generator
class GroupAlgebraWordProblemGenerator(GroupAlgebraGenerator):
    generator_id = "msc16_group_algebra_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _group_algebra_word(spec)


@register_generator
class FreeGroupWordGenerator(L3SpecGenerator):
    generator_id = "msc20_free_group_v1"
    verifier_id = "msc20_free_group_word_verifier_v1"
    msc_codes = ("20F05",)
    msc_primary = "20"
    branch_name = "free_group_word"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc20_free_group_word_family"
    seed_scope = "msc20_free_group_word_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _free_group_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _free_group_symbolic(spec)


@register_generator
class FreeGroupWordProblemGenerator(FreeGroupWordGenerator):
    generator_id = "msc20_free_group_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _free_group_word(spec)


@register_generator
class VotingTheoryGenerator(L3SpecGenerator):
    generator_id = "msc91_voting_theory_v1"
    verifier_id = "msc91_voting_theory_verifier_v1"
    msc_codes = ("91B12",)
    msc_primary = "91"
    branch_name = "voting_theory"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc91_voting_theory_family"
    seed_scope = "msc91_voting_theory_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _voting_spec(rng, difficulty)

    def _render(self, spec: dict[str, Any]) -> str:
        return _voting_symbolic(spec)


@register_generator
class VotingTheoryWordProblemGenerator(VotingTheoryGenerator):
    generator_id = "msc91_voting_theory_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _voting_word(spec)
