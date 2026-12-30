from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_RELATION_FIELDS = [
    "reflexive_closure",
    "symmetric_closure",
    "transitive_closure",
    "is_equivalence",
    "equivalence_classes",
]
_FUNCTION_FIELDS = ["image", "fibers", "injective", "surjective", "bijective"]
_PARTITION_FIELDS = [
    "conjugate",
    "hook_lengths",
    "hook_product",
    "standard_tableau_count",
    "power_sums",
]
_STRING_FIELDS = ["edit_distance", "alignment", "prefix_function", "shortest_period"]

_MAX_RELATION_DOMAIN = 12
_MAX_FUNCTION_SET_SIZE = 14
_MAX_PARTITION_SIZE = 40
_MAX_PARTITION_LENGTH = 12
_MAX_POINT_DIMENSION = 8
_MAX_POINT_MAGNITUDE = 100
_MAX_POWER_EXPONENT = 12
_MIN_POWER_EXPONENT = -12
_MAX_STRING_LENGTH = 20
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _pairs(relation: set[tuple[int, int]]) -> list[list[int]]:
    return [[left, right] for left, right in sorted(relation)]


def _reflexive_closure(n: int, relation: set[tuple[int, int]]) -> set[tuple[int, int]]:
    return relation | {(value, value) for value in range(n)}


def _symmetric_closure(relation: set[tuple[int, int]]) -> set[tuple[int, int]]:
    return relation | {(right, left) for left, right in relation}


def _transitive_closure(n: int, relation: set[tuple[int, int]]) -> set[tuple[int, int]]:
    reachable = [[False] * n for _ in range(n)]
    for left, right in relation:
        reachable[left][right] = True
    for middle in range(n):
        for left in range(n):
            if reachable[left][middle]:
                for right in range(n):
                    reachable[left][right] |= reachable[middle][right]
    return {(left, right) for left in range(n) for right in range(n) if reachable[left][right]}


def _is_equivalence(n: int, relation: set[tuple[int, int]]) -> bool:
    return (
        _reflexive_closure(n, relation) == relation
        and _symmetric_closure(relation) == relation
        and _transitive_closure(n, relation) == relation
    )


def _equivalence_classes(n: int, relation: set[tuple[int, int]]) -> list[list[int]]:
    if not _is_equivalence(n, relation):
        return []
    unseen = set(range(n))
    classes: list[list[int]] = []
    while unseen:
        root = min(unseen)
        unseen.remove(root)
        block = {root}
        frontier = [root]
        while frontier:
            current = frontier.pop()
            neighbours = {right for left, right in relation if left == current and right in unseen}
            neighbours.update(
                left for left, right in relation if right == current and left in unseen
            )
            for neighbour in sorted(neighbours):
                unseen.remove(neighbour)
                block.add(neighbour)
                frontier.append(neighbour)
        classes.append(sorted(block))
    return sorted(classes, key=lambda block: block[0])


def _relation_answer(
    n: int,
    relation: list[tuple[int, int]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    relation_set = set(relation)
    reflexive = _pairs(_reflexive_closure(n, relation_set))
    symmetric = _pairs(_symmetric_closure(relation_set))
    transitive = _pairs(_transitive_closure(n, relation_set))
    equivalence = _is_equivalence(n, relation_set)
    classes = _equivalence_classes(n, relation_set)
    answer = {
        "reflexive_closure": reflexive,
        "symmetric_closure": symmetric,
        "transitive_closure": transitive,
        "is_equivalence": equivalence,
        "equivalence_classes": classes,
    }
    steps = (
        step_text(
            "relation_closures",
            reflexive_closure=reflexive,
            symmetric_closure=symmetric,
            transitive_closure=transitive,
        ),
        step_text(
            "equivalence_partition",
            is_equivalence=equivalence,
            equivalence_classes=classes,
        ),
    )
    return answer, steps


def _random_equivalence_relation(rng: random.Random, n: int) -> set[tuple[int, int]]:
    block_count = rng.randint(3, max(3, n - 2))
    labels = list(range(block_count))
    labels.extend(rng.randrange(block_count) for _ in range(n - block_count))
    rng.shuffle(labels)
    return {
        (left, right) for left in range(n) for right in range(n) if labels[left] == labels[right]
    }


def _relation_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    n = min(5 + difficulty + rng.randint(0, 1), _MAX_RELATION_DOMAIN)
    style = rng.randrange(4)
    if style == 0:
        probability = min(0.18 + 0.045 * difficulty, 0.72)
        relation = {
            (left, right) for left in range(n) for right in range(n) if rng.random() < probability
        }
    elif style in (1, 2):
        relation = _random_equivalence_relation(rng, n)
        if style == 2:
            candidates = [(left, right) for left in range(n) for right in range(n) if left != right]
            left, right = candidates[rng.randrange(len(candidates))]
            if (left, right) in relation:
                relation.remove((left, right))
            else:
                relation.add((left, right))
    else:
        seeded = {
            (left, right)
            for left in range(n)
            for right in range(n)
            if rng.random() < min((0.8 + 0.04 * difficulty) / n, 0.40)
        }
        relation = _transitive_closure(n, seeded)
        if rng.randrange(2) == 0:
            relation = _reflexive_closure(n, relation)
    return {"n": n, "relation": _pairs(relation)}


def _function_answer(
    domain_size: int,
    codomain_size: int,
    mapping: list[int],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    fibers = [
        [source for source, target in enumerate(mapping) if target == value]
        for value in range(codomain_size)
    ]
    image = sorted(set(mapping))
    injective = all(len(fiber) <= 1 for fiber in fibers)
    surjective = all(fibers)
    bijective = injective and surjective
    answer = {
        "image": image,
        "fibers": fibers,
        "injective": injective,
        "surjective": surjective,
        "bijective": bijective,
    }
    steps = (
        step_text("function_image_fibers", image=image, fibers=fibers),
        step_text(
            "function_classification",
            injective=injective,
            surjective=surjective,
            bijective=bijective,
        ),
    )
    return answer, steps


def _function_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    domain_size = min(5 + difficulty + rng.randint(0, 1), _MAX_FUNCTION_SET_SIZE)
    codomain_size = max(
        1,
        min(domain_size + rng.randint(-2, 2), _MAX_FUNCTION_SET_SIZE),
    )
    mapping = [rng.randrange(codomain_size) for _ in range(domain_size)]
    style = rng.randrange(5)
    if style == 1 and domain_size <= codomain_size:
        values = list(range(codomain_size))
        rng.shuffle(values)
        mapping = values[:domain_size]
    elif style == 2 and domain_size >= codomain_size:
        mapping = list(range(codomain_size))
        mapping.extend(rng.randrange(codomain_size) for _ in range(domain_size - codomain_size))
        rng.shuffle(mapping)
    elif style == 3:
        mapping = [rng.randrange(codomain_size) for _ in range(domain_size)]
        if domain_size > 1:
            mapping[1] = mapping[0]
    elif style == 4 and codomain_size > 1:
        mapping = [rng.randrange(codomain_size - 1) for _ in range(domain_size)]
    return {
        "mode": "function",
        "domain_size": domain_size,
        "codomain_size": codomain_size,
        "mapping": mapping,
    }


def _relation_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "finite_relation",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_RELATION_FIELDS)},
    }


def _function_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "finite_relation",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_FUNCTION_FIELDS)},
    }


def _relation_text(relation: list[list[int]]) -> str:
    if not relation:
        return "R = ∅"
    return "R = {" + ", ".join(f"({left},{right})" for left, right in relation) + "}"


def _mapping_text(mapping: list[int]) -> str:
    return ", ".join(f"f({source}) = {target}" for source, target in enumerate(mapping))


def _finite_relation_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    if inputs.get("mode") == "function":
        domain_size = inputs["domain_size"]
        codomain_size = inputs["codomain_size"]
        assignments = _mapping_text(inputs["mapping"])
        if word:
            opening = (
                f"A routing table assigns each of {domain_size} input channels, "
                f"labelled 0 through {domain_size - 1}, to exactly one of "
                f"{codomain_size} output bins, labelled 0 through "
                f"{codomain_size - 1}. The complete assignment is {assignments}. "
            )
        else:
            opening = (
                f"Let A = {{0,1,...,{domain_size - 1}}} and "
                f"B = {{0,1,...,{codomain_size - 1}}}, and define "
                f"f: A -> B by {assignments}. "
            )
        return (
            opening + "The image is the increasing list of values attained by f. The "
            "fibers field is the list indexed by y = 0,1,...,"
            f"{codomain_size - 1}, where entry y is the increasing list of all "
            "x with f(x) = y; include empty entries. injective means every "
            "fiber has at most one element, surjective means every fiber is "
            "nonempty, and bijective means both. Return a JSON object with "
            "exactly the keys image, fibers, injective, surjective, and "
            "bijective."
        )

    n = inputs["n"]
    relation_description = _relation_text(inputs["relation"])
    if word:
        opening = (
            f"A club has {n} members labelled 0 through {n - 1}. A directed "
            "relationship R records exactly the ordered pairs (x,y) for which "
            f"member x is related to member y. {relation_description}. "
        )
    else:
        opening = f"Let D = {{0,1,...,{n - 1}}}. {relation_description}. "
    return (
        opening + "The reflexive closure adds every missing pair (x,x). The symmetric "
        "closure adds (y,x) whenever (x,y) is present. The transitive closure "
        "contains (x,z) exactly when a directed path with at least one edge "
        "leads from x to z. The relation is an equivalence relation only when "
        "the original R is simultaneously reflexive, symmetric, and transitive. "
        "Write every closure as a lexicographically sorted list of [x,y] pairs. "
        "When R is an equivalence relation, equivalence_classes lists its "
        "blocks, each in increasing order and the blocks ordered by their least "
        "elements; otherwise equivalence_classes is []. Return a JSON object "
        "with exactly the keys reflexive_closure, symmetric_closure, "
        "transitive_closure, is_equivalence, and equivalence_classes."
    )


def _hook_data(partition: list[int]) -> tuple[list[int], list[list[int]], int, int]:
    conjugate = [
        sum(1 for part in partition if part >= column) for column in range(1, partition[0] + 1)
    ]
    hook_lengths: list[list[int]] = []
    hook_product = 1
    for row, part in enumerate(partition):
        hook_row: list[int] = []
        for column in range(part):
            hook = partition[row] - column + conjugate[column] - row - 1
            hook_row.append(hook)
            hook_product *= hook
        hook_lengths.append(hook_row)
    factorial = Fraction(1)
    for value in range(2, sum(partition) + 1):
        factorial *= value
    tableau_count = factorial / hook_product
    if tableau_count.denominator != 1:
        raise ValueError("hook length formula did not give an integer")
    return conjugate, hook_lengths, hook_product, tableau_count.numerator


def _power_sum(point: list[int], exponent: int) -> Fraction:
    total = Fraction(0)
    for value in point:
        if exponent < 0 and value == 0:
            raise ValueError("a negative power is undefined at zero")
        total += Fraction(value) ** exponent
    return total


def _partition_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    minimum_size = 3 + difficulty
    maximum_size = min(6 + 2 * difficulty, _MAX_PARTITION_SIZE)
    size = rng.randint(minimum_size, maximum_size)
    length_cap = min(2 + difficulty // 2, _MAX_PARTITION_LENGTH, size - 1)
    length = rng.randint(2, length_cap)
    cuts = sorted(rng.sample(range(1, size), length - 1))
    parts = [right - left for left, right in zip((0, *cuts), (*cuts, size), strict=True)]
    partition = sorted(parts, reverse=True)

    dimension = min(4 + difficulty // 3, _MAX_POINT_DIMENSION)
    point_bound = min(2 + difficulty, _MAX_POINT_MAGNITUDE)
    point = [rng.randint(-point_bound, point_bound) for _ in range(dimension)]
    if not any(point):
        point[rng.randrange(dimension)] = 1

    positive_cap = min(2 + difficulty // 2, _MAX_POWER_EXPONENT)
    negative_cap = min(1 + difficulty // 3, -_MIN_POWER_EXPONENT)
    exponent_pool = list(range(-negative_cap, 0)) + list(range(positive_cap + 1))
    exponent_count = min(1 + difficulty // 3, 6, len(exponent_pool))
    exponents = sorted(rng.sample(exponent_pool, exponent_count))
    while exponents == [0]:
        exponents = sorted(rng.sample(exponent_pool, exponent_count))
    if any(exponent < 0 for exponent in exponents):
        point = [value if value != 0 else rng.choice((-1, 1)) for value in point]
    return {
        "partition": partition,
        "point": point,
        "power_exponents": exponents,
    }


def _partition_answer(
    partition: list[int],
    point: list[int],
    power_exponents: list[int],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    conjugate, hook_lengths, hook_product, tableau_count = _hook_data(partition)
    power_sums = [fraction_text(_power_sum(point, exponent)) for exponent in power_exponents]
    answer = {
        "conjugate": conjugate,
        "hook_lengths": hook_lengths,
        "hook_product": hook_product,
        "standard_tableau_count": tableau_count,
        "power_sums": power_sums,
    }
    steps = (
        step_text(
            "conjugate_hooks",
            conjugate=conjugate,
            hook_lengths=hook_lengths,
        ),
        step_text(
            "hook_formula",
            n=sum(partition),
            hook_product=hook_product,
            standard_tableau_count=tableau_count,
        ),
        step_text(
            "power_sums",
            power_exponents=list(power_exponents),
            power_sums=power_sums,
        ),
    )
    return answer, steps


def _partition_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "partition_hooks",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_PARTITION_FIELDS)},
    }


def _partition_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    partition_text = "(" + ", ".join(str(part) for part in inputs["partition"]) + ")"
    point_text = "(" + ", ".join(str(value) for value in inputs["point"]) + ")"
    exponent_text = ", ".join(str(value) for value in inputs["power_exponents"])
    if word:
        opening = (
            f"A staircase diagram has row lengths lambda = {partition_text}, "
            "listed from top to bottom. Separately, let x = "
            f"{point_text} in exact rational coordinates. "
        )
    else:
        opening = (
            f"Let lambda = {partition_text} be an integer partition written in "
            f"nonincreasing order, and let x = {point_text}. "
        )
    return (
        opening + "The conjugate partition lambda' has one part for each column, equal "
        "to the number of rows containing that column. For a cell in row i and "
        "column j (both zero-based), its hook length is lambda_i - j + "
        "lambda'_j - i - 1. The hook_lengths answer is the row-by-row matrix "
        "of these lengths, hook_product is their product, and "
        "standard_tableau_count is n!/hook_product where n is the sum of the "
        "parts. For each exponent k, in the given order, compute the power sum "
        "p_k(x) = sum_i x_i^k; negative exponents use exact rational "
        "arithmetic, and x_i^0 = 1 for every coordinate including x_i = 0. "
        f"The power_exponents list is [{exponent_text}]. Return a "
        "JSON object with exactly the keys conjugate, hook_lengths, "
        "hook_product, standard_tableau_count, and power_sums. The last field "
        "is the list of exact integer or fraction strings p_k(x), in the same "
        "order as the requested exponents."
    )


def _random_string(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(_ALPHABET) for _ in range(length))


def _mutated_string(rng: random.Random, source: str, edit_count: int) -> str:
    chars = list(source)
    for _ in range(edit_count):
        operation = rng.randrange(3)
        if operation == 0 and chars:
            chars[rng.randrange(len(chars))] = rng.choice(_ALPHABET)
        elif operation == 1 and chars:
            del chars[rng.randrange(len(chars))]
        else:
            chars.insert(rng.randrange(len(chars) + 1), rng.choice(_ALPHABET))
        if len(chars) > _MAX_STRING_LENGTH:
            del chars[rng.randrange(len(chars))]
    return "".join(chars)


def _random_pattern(rng: random.Random, length: int) -> str:
    if length <= 1 or rng.randrange(2) == 0:
        return _random_string(rng, length)
    period = rng.randint(1, max(1, length // 2))
    base = _random_string(rng, period)
    pattern = (base * ((length + period - 1) // period))[:length]
    if rng.randrange(3) == 0:
        position = rng.randrange(length)
        pattern = pattern[:position] + rng.choice(_ALPHABET) + pattern[position + 1 :]
    return pattern


def _string_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    maximum_length = min(2 * difficulty, _MAX_STRING_LENGTH)
    minimum_length = max(1, maximum_length - 4)
    source = _random_string(rng, rng.randint(minimum_length, maximum_length))
    if rng.randrange(3) == 0:
        target = _random_string(rng, rng.randint(minimum_length, maximum_length))
    else:
        target = _mutated_string(rng, source, 1 + difficulty // 3)
        if not target:
            target = _random_string(rng, 1)
    pattern_length = rng.randint(minimum_length, maximum_length)
    return {
        "source": source,
        "target": target,
        "pattern": _random_pattern(rng, pattern_length),
    }


def _edit_alignment(
    source: str,
    target: str,
) -> tuple[int, list[list[int]], list[dict[str, str]]]:
    rows, columns = len(source) + 1, len(target) + 1
    dp = [[0] * columns for _ in range(rows)]
    for row in range(rows):
        dp[row][0] = row
    for column in range(columns):
        dp[0][column] = column
    for row in range(1, rows):
        for column in range(1, columns):
            cost = 0 if source[row - 1] == target[column - 1] else 1
            dp[row][column] = min(
                dp[row - 1][column - 1] + cost,
                dp[row - 1][column] + 1,
                dp[row][column - 1] + 1,
            )

    backward: list[dict[str, str]] = []
    row, column = len(source), len(target)
    while row > 0 or column > 0:
        diagonal = row > 0 and column > 0 and dp[row][column] == dp[row - 1][column - 1] + 1
        if (
            row > 0
            and column > 0
            and source[row - 1] == target[column - 1]
            and dp[row][column] == dp[row - 1][column - 1]
        ):
            operation = "match"
        elif diagonal:
            operation = "substitution"
        elif row > 0 and dp[row][column] == dp[row - 1][column] + 1:
            operation = "deletion"
        elif column > 0 and dp[row][column] == dp[row][column - 1] + 1:
            operation = "insertion"
        else:
            raise ValueError("inconsistent edit-distance backtrace")

        if operation in {"match", "substitution"}:
            backward.append(
                {
                    "op": operation,
                    "source_char": source[row - 1],
                    "target_char": target[column - 1],
                }
            )
            row -= 1
            column -= 1
        elif operation == "deletion":
            backward.append({"op": operation, "source_char": source[row - 1], "target_char": ""})
            row -= 1
        else:
            backward.append({"op": operation, "source_char": "", "target_char": target[column - 1]})
            column -= 1
    backward.reverse()
    return dp[len(source)][len(target)], dp, backward


def _prefix_function(text: str) -> list[int]:
    prefix = [0] * len(text)
    for index in range(1, len(text)):
        matched = prefix[index - 1]
        while matched > 0 and text[index] != text[matched]:
            matched = prefix[matched - 1]
        if text[index] == text[matched]:
            matched += 1
        prefix[index] = matched
    return prefix


def _string_answer(
    source: str,
    target: str,
    pattern: str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    distance, dp, alignment = _edit_alignment(source, target)
    prefix = _prefix_function(pattern)
    period = len(pattern) - prefix[-1] if pattern else 0
    answer = {
        "edit_distance": distance,
        "alignment": alignment,
        "prefix_function": prefix,
        "shortest_period": period,
    }
    steps = (
        step_text("edit_distance_dp", edit_distance=distance, dp_matrix=dp),
        step_text("optimal_alignment", alignment=alignment),
        step_text(
            "prefix_function_period",
            prefix_function=prefix,
            shortest_period=period,
        ),
    )
    return answer, steps


def _string_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "string_algorithm",
        "inputs": inputs,
        "answer_schema": {"kind": "json_object", "fields": list(_STRING_FIELDS)},
    }


def _string_prompt(spec: dict[str, Any], *, word: bool) -> str:
    source = spec["inputs"]["source"]
    target = spec["inputs"]["target"]
    pattern = spec["inputs"]["pattern"]
    if word:
        opening = (
            "A text-editing system changes the source string "
            f's = "{source}" into the target string t = "{target}". A separate '
            f'pattern string p = "{pattern}" is used for prefix matching. '
        )
    else:
        opening = f'Let s = "{source}", t = "{target}", and p = "{pattern}" be lowercase strings. '
    return (
        opening + "Compute the unit-cost Levenshtein edit_distance from s to t, using "
        "substitution, deletion, and insertion, each of cost one. Return an "
        "optimal alignment as a forward list of records. Each record has keys "
        "op, source_char, and target_char. op is match, substitution, deletion, "
        "or insertion; a match copies an equal character, substitution replaces "
        "the source character by the target character, deletion consumes only "
        "the source character, and insertion consumes only the target "
        "character. Use the empty string for a consumed-side character that is "
        "absent. During backward reconstruction from the dynamic-programming "
        "table, prefer substitution, then deletion, then insertion whenever "
        "more than one operation is optimal; equal characters are emitted as a "
        "match first. Also compute the prefix_function of p, where entry i is "
        "the length of the longest proper prefix of p[:i+1] that is also a "
        "suffix. shortest_period is the smallest positive period d with "
        "text[i] = text[i+d] whenever both indices are valid, or the full "
        "length when no smaller positive period exists; use 0 for the empty "
        "string. Return a JSON object with exactly the keys edit_distance, "
        "alignment, prefix_function, and shortest_period."
    )


@register_generator
class RelationTheoryGenerator(L3SpecGenerator):
    generator_id = "msc03_relation_theory_v1"
    verifier_id = "msc03_relation_theory_verifier_v1"
    msc_codes = ("03E20",)
    msc_primary = "03"
    branch_name = "relation_theory"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc03_relation_theory_family"
    seed_scope = "msc03_relation_theory_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        if rng.randrange(2) == 0:
            inputs = _relation_inputs(rng, difficulty)
            spec = _relation_spec(inputs)
            answer, steps = _relation_answer(
                inputs["n"],
                [tuple(pair) for pair in inputs["relation"]],
            )
            structure_key = "finite_relation:" + json_answer({"mode": "relation", **inputs})
        else:
            inputs = _function_inputs(rng, difficulty)
            spec = _function_spec(inputs)
            answer, steps = _function_answer(
                inputs["domain_size"],
                inputs["codomain_size"],
                inputs["mapping"],
            )
            structure_key = "finite_relation:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _finite_relation_prompt(spec, word=False)


@register_generator
class RelationTheoryWordProblemGenerator(RelationTheoryGenerator):
    generator_id = "msc03_relation_theory_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _finite_relation_prompt(spec, word=True)


@register_generator
class PartitionHooksGenerator(L3SpecGenerator):
    generator_id = "msc05_partition_hooks_v1"
    verifier_id = "msc05_partition_hooks_verifier_v1"
    msc_codes = ("05E10",)
    msc_primary = "05"
    branch_name = "partition_hooks"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc05_partition_hooks_family"
    seed_scope = "msc05_partition_hooks_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _partition_inputs(rng, difficulty)
        spec = _partition_spec(inputs)
        answer, steps = _partition_answer(
            inputs["partition"],
            inputs["point"],
            inputs["power_exponents"],
        )
        structure_key = "partition_hooks:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _partition_prompt(spec, word=False)


@register_generator
class PartitionHooksWordProblemGenerator(PartitionHooksGenerator):
    generator_id = "msc05_partition_hooks_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _partition_prompt(spec, word=True)


@register_generator
class StringAlgorithmGenerator(L3SpecGenerator):
    generator_id = "msc68_string_algorithm_v1"
    verifier_id = "msc68_string_algorithm_verifier_v1"
    msc_codes = ("68R15",)
    msc_primary = "68"
    branch_name = "string_algorithms"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc68_string_algorithm_family"
    seed_scope = "msc68_string_algorithm_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _string_inputs(rng, difficulty)
        spec = _string_spec(inputs)
        answer, steps = _string_answer(
            inputs["source"],
            inputs["target"],
            inputs["pattern"],
        )
        structure_key = "string_algorithm:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _string_prompt(spec, word=False)


@register_generator
class StringAlgorithmWordProblemGenerator(StringAlgorithmGenerator):
    generator_id = "msc68_string_algorithm_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _string_prompt(spec, word=True)
