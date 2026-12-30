from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text

_MAX_RELATION_DOMAIN = 12
_MAX_FUNCTION_SET_SIZE = 14
_MAX_PARTITION_SIZE = 40
_MAX_PARTITION_LENGTH = 12
_MAX_POINT_DIMENSION = 8
_MAX_POINT_MAGNITUDE = 100
_MAX_POWER_EXPONENT = 12
_MIN_POWER_EXPONENT = -12
_MAX_STRING_LENGTH = 20


def _bounded_int(value: object, *, minimum: int, maximum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} must lie in [{minimum},{maximum}]")
    return value


def _validate_envelope(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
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
    classes = _equivalence_classes(n, relation_set)
    equivalence = _is_equivalence(n, relation_set)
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
    answer = {
        "image": image,
        "fibers": fibers,
        "injective": injective,
        "surjective": surjective,
        "bijective": injective and surjective,
    }
    steps = (
        step_text("function_image_fibers", image=image, fibers=fibers),
        step_text(
            "function_classification",
            injective=injective,
            surjective=surjective,
            bijective=injective and surjective,
        ),
    )
    return answer, steps


def _parse_relation_inputs(
    inputs: Mapping[str, Any],
) -> tuple[str, int, list[tuple[int, int]], int, list[int]]:
    mode = inputs.get("mode")
    if mode not in (None, "relation", "function"):
        raise CandidateParseError("unknown finite-relation mode")
    if mode == "function":
        domain_size = _bounded_int(
            inputs.get("domain_size"),
            minimum=1,
            maximum=_MAX_FUNCTION_SET_SIZE,
            label="domain_size",
        )
        codomain_size = _bounded_int(
            inputs.get("codomain_size"),
            minimum=1,
            maximum=_MAX_FUNCTION_SET_SIZE,
            label="codomain_size",
        )
        raw_mapping = inputs.get("mapping")
        if not isinstance(raw_mapping, list) or len(raw_mapping) != domain_size:
            raise CandidateParseError("mapping must list one target per domain element")
        targets: list[int | None]
        if all(not isinstance(value, bool) and isinstance(value, int) for value in raw_mapping):
            targets = list(raw_mapping)
        elif all(isinstance(value, (list, tuple)) and len(value) == 2 for value in raw_mapping):
            targets = [None] * domain_size
            seen: set[int] = set()
            for raw_pair in raw_mapping:
                source, target = raw_pair
                if (
                    isinstance(source, bool)
                    or not isinstance(source, int)
                    or not 0 <= source < domain_size
                    or source in seen
                    or isinstance(target, bool)
                    or not isinstance(target, int)
                ):
                    raise CandidateParseError("invalid mapping pair")
                seen.add(source)
                targets[source] = target
        else:
            raise CandidateParseError("mapping must be a target list or a pair list")
        if any(target is None for target in targets):
            raise CandidateParseError("mapping does not cover the whole domain")
        mapping = [
            _bounded_int(
                target,
                minimum=0,
                maximum=codomain_size - 1,
                label="mapping target",
            )
            for target in targets
        ]
        return mode, domain_size, [], codomain_size, mapping

    n = _bounded_int(
        inputs.get("n"),
        minimum=1,
        maximum=_MAX_RELATION_DOMAIN,
        label="domain size",
    )
    raw_relation = inputs.get("relation")
    if not isinstance(raw_relation, list) or len(raw_relation) > n * n:
        raise CandidateParseError("relation must be a bounded list of ordered pairs")
    relation: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for raw_pair in raw_relation:
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
            raise CandidateParseError("each relation entry must be [x,y]")
        left, right = raw_pair
        if (
            isinstance(left, bool)
            or not isinstance(left, int)
            or isinstance(right, bool)
            or not isinstance(right, int)
            or not 0 <= left < n
            or not 0 <= right < n
        ):
            raise CandidateParseError("relation coordinate out of range")
        pair = (left, right)
        if pair in seen_pairs:
            raise CandidateParseError("relation contains a duplicate pair")
        seen_pairs.add(pair)
        relation.append(pair)
    relation.sort()
    return mode, n, relation, n, []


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
        raise CandidateParseError("nonintegral standard tableau count")
    return conjugate, hook_lengths, hook_product, tableau_count.numerator


def _power_sum(point: list[int], exponent: int) -> Fraction:
    total = Fraction(0)
    for value in point:
        if exponent < 0 and value == 0:
            raise CandidateParseError("negative powers require nonzero point coordinates")
        total += Fraction(value) ** exponent
    return total


def _parse_partition_inputs(
    inputs: Mapping[str, Any],
) -> tuple[list[int], list[int], list[int]]:
    raw_partition = inputs.get("partition")
    if not isinstance(raw_partition, list) or not 1 <= len(raw_partition) <= _MAX_PARTITION_LENGTH:
        raise CandidateParseError("partition must be a bounded nonempty list")
    partition: list[int] = []
    for value in raw_partition:
        partition.append(
            _bounded_int(
                value,
                minimum=1,
                maximum=_MAX_PARTITION_SIZE,
                label="partition part",
            )
        )
    if any(left < right for left, right in zip(partition, partition[1:], strict=False)):
        raise CandidateParseError("partition parts must be in nonincreasing order")
    if sum(partition) > _MAX_PARTITION_SIZE:
        raise CandidateParseError("partition size is too large")

    raw_point = inputs.get("point")
    if not isinstance(raw_point, list) or not 1 <= len(raw_point) <= _MAX_POINT_DIMENSION:
        raise CandidateParseError("point must be a bounded nonempty integer list")
    point = [
        _bounded_int(
            value,
            minimum=-_MAX_POINT_MAGNITUDE,
            maximum=_MAX_POINT_MAGNITUDE,
            label="point coordinate",
        )
        for value in raw_point
    ]

    raw_exponents = inputs.get("power_exponents")
    if not isinstance(raw_exponents, list) or not 1 <= len(raw_exponents) <= 8:
        raise CandidateParseError("power_exponents must be a bounded nonempty list")
    exponents = [
        _bounded_int(
            value,
            minimum=_MIN_POWER_EXPONENT,
            maximum=_MAX_POWER_EXPONENT,
            label="power exponent",
        )
        for value in raw_exponents
    ]
    if any(exponent < 0 for exponent in exponents) and any(value == 0 for value in point):
        raise CandidateParseError("negative powers require nonzero point coordinates")
    return partition, point, exponents


def _partition_answer(
    partition: list[int],
    point: list[int],
    exponents: list[int],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    conjugate, hook_lengths, hook_product, tableau_count = _hook_data(partition)
    power_sums = [fraction_text(_power_sum(point, exponent)) for exponent in exponents]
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
            power_exponents=list(exponents),
            power_sums=power_sums,
        ),
    )
    return answer, steps


def _parse_string_inputs(inputs: Mapping[str, Any]) -> tuple[str, str, str]:
    values: list[str] = []
    for key in ("source", "target", "pattern"):
        value = inputs.get(key)
        if not isinstance(value, str) or len(value) > _MAX_STRING_LENGTH:
            raise CandidateParseError(f"{key} must be a string of length at most 20")
        if any(character < "a" or character > "z" for character in value):
            raise CandidateParseError(f"{key} must contain lowercase letters only")
        values.append(value)
    return values[0], values[1], values[2]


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
        if (
            row > 0
            and column > 0
            and source[row - 1] == target[column - 1]
            and dp[row][column] == dp[row - 1][column - 1]
        ):
            operation = "match"
        elif row > 0 and column > 0 and dp[row][column] == dp[row - 1][column - 1] + 1:
            operation = "substitution"
        elif row > 0 and dp[row][column] == dp[row - 1][column] + 1:
            operation = "deletion"
        elif column > 0 and dp[row][column] == dp[row][column - 1] + 1:
            operation = "insertion"
        else:
            raise CandidateParseError("inconsistent edit-distance backtrace")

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


@register_verifier
class RelationTheoryVerifier(L3SpecVerifierBase):
    verifier_id = "msc03_relation_theory_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _validate_envelope(spec, "finite_relation")
        mode, n, relation, codomain_size, mapping = _parse_relation_inputs(inputs)
        if mode == "function":
            return _function_answer(len(mapping), codomain_size, mapping)
        return _relation_answer(n, relation)


@register_verifier
class PartitionHooksVerifier(L3SpecVerifierBase):
    verifier_id = "msc05_partition_hooks_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _validate_envelope(spec, "partition_hooks")
        partition, point, exponents = _parse_partition_inputs(inputs)
        return _partition_answer(partition, point, exponents)


@register_verifier
class StringAlgorithmVerifier(L3SpecVerifierBase):
    verifier_id = "msc68_string_algorithm_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        inputs = _validate_envelope(spec, "string_algorithm")
        source, target, pattern = _parse_string_inputs(inputs)
        return _string_answer(source, target, pattern)
