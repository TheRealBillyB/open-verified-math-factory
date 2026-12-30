from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text
from .wave2_common import fraction_text

_MAX_FINITE_MODEL_DOMAIN = 8
_FINITE_MODEL_FORMULAS = ("all_exists", "exists_forall", "all_unique")
_MAX_LATTICE_ELEMENTS = 16
_LATTICE_MODES = ("boolean", "chain", "diamond", "pentagon")


def _exact_integer(value: Fraction, *, label: str) -> int:
    if value.denominator != 1:
        raise CandidateParseError(f"{label} must be integral, got {fraction_text(value)}")
    return value.numerator


def _bounded_int(value: object, *, minimum: int, maximum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CandidateParseError(f"{label} must be an integer")
    if not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} must lie in [{minimum},{maximum}]")
    return value


def _label_sort_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (0, value)
    return (1, str(value))


def _relation_matrix(
    n: int,
    relation: Sequence[tuple[int, int]],
) -> list[list[int]]:
    matrix = [[0] * n for _ in range(n)]
    for x, y in relation:
        matrix[x][y] = 1
    return matrix


def _finite_model_answer(
    n: int,
    relation: Sequence[tuple[int, int]],
    formula: str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    matrix = _relation_matrix(n, relation)
    outdegrees = [sum(row) for row in matrix]

    if formula == "all_exists":
        truth = all(outdegree > 0 for outdegree in outdegrees)
        product = Fraction(1, 1)
        for outdegree in outdegrees:
            product *= outdegree
        witness_count = _exact_integer(product, label="Skolem function count")
        if truth:
            witnesses: list[Any] = [next(y for y in range(n) if matrix[x][y]) for x in range(n)]
        else:
            witnesses = []
    elif formula == "exists_forall":
        full_rows = [x for x in range(n) if outdegrees[x] == n]
        truth = bool(full_rows)
        witness_count = len(full_rows)
        witnesses = full_rows
    elif formula == "all_unique":
        truth = all(outdegree == 1 for outdegree in outdegrees)
        witness_count = 1 if truth else 0
        if truth:
            witnesses = [[x, next(y for y in range(n) if matrix[x][y])] for x in range(n)]
        else:
            witnesses = []
    else:
        raise CandidateParseError(f"unknown finite-model formula: {formula}")

    answer = {
        "formula": formula,
        "truth": truth,
        "witness_count": witness_count,
        "witnesses": witnesses,
    }
    steps = (
        step_text("relation_matrix", n=n, matrix=matrix),
        step_text(
            "formula_evaluation",
            formula=formula,
            outdegrees=outdegrees,
            truth=truth,
            witness_count=witness_count,
        ),
        step_text("witnesses", formula=formula, witnesses=witnesses),
    )
    return answer, steps


def _parse_finite_model_spec(
    spec: Mapping[str, Any],
) -> tuple[int, list[tuple[int, int]], str]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != "finite_model":
        raise CandidateParseError("unexpected task_type for finite-model verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")

    n = _bounded_int(
        inputs.get("n"),
        minimum=1,
        maximum=_MAX_FINITE_MODEL_DOMAIN,
        label="domain size",
    )
    formula = inputs.get("formula")
    if formula not in _FINITE_MODEL_FORMULAS:
        raise CandidateParseError("unknown finite-model formula")

    raw_relation = inputs.get("relation")
    if not isinstance(raw_relation, list):
        raise CandidateParseError("relation must be a list of ordered pairs")
    if len(raw_relation) > n * n:
        raise CandidateParseError("relation has more pairs than the domain allows")
    relation: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw_pair in raw_relation:
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
            raise CandidateParseError("each relation entry must be [x,y]")
        x, y = raw_pair
        if isinstance(x, bool) or not isinstance(x, int):
            raise CandidateParseError("relation coordinates must be integers")
        if isinstance(y, bool) or not isinstance(y, int):
            raise CandidateParseError("relation coordinates must be integers")
        if not 0 <= x < n or not 0 <= y < n:
            raise CandidateParseError("relation coordinate out of range")
        pair = (x, y)
        if pair in seen:
            raise CandidateParseError("relation contains a duplicate pair")
        seen.add(pair)
        relation.append(pair)
    relation.sort()
    return n, relation, formula


def _parse_lattice_spec(
    spec: Mapping[str, Any],
) -> tuple[str, list[Any], list[list[Any]], list[list[bool]]]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != "finite_lattice":
        raise CandidateParseError("unexpected task_type for finite-lattice verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")

    mode = inputs.get("mode")
    if mode is not None and mode not in _LATTICE_MODES:
        raise CandidateParseError("unknown finite-lattice mode")
    raw_elements = inputs.get("elements")
    if not isinstance(raw_elements, list) or not 1 <= len(raw_elements) <= _MAX_LATTICE_ELEMENTS:
        raise CandidateParseError("elements must be a nonempty list of at most 16 labels")
    elements: list[Any] = []
    for element in raw_elements:
        if isinstance(element, bool) or not isinstance(element, (int, str)):
            raise CandidateParseError("element labels must be integers or strings")
        elements.append(element)
    if len(set(elements)) != len(elements):
        raise CandidateParseError("element labels must be distinct")

    index = {element: position for position, element in enumerate(elements)}
    size = len(elements)
    raw_order = inputs.get("order_pairs")
    if not isinstance(raw_order, list) or len(raw_order) > size * size:
        raise CandidateParseError("order_pairs must be a bounded list of pairs")

    order_set: set[tuple[Any, Any]] = set()
    for raw_pair in raw_order:
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
            raise CandidateParseError("each order pair must be [a,b]")
        left, right = raw_pair
        if any(
            isinstance(endpoint, bool) or not isinstance(endpoint, (int, str))
            for endpoint in (left, right)
        ):
            raise CandidateParseError("order pair endpoints must be integer or string labels")
        if left not in index or right not in index:
            raise CandidateParseError("order pair references an unknown element")
        pair = (left, right)
        if pair in order_set:
            raise CandidateParseError("order_pairs contains a duplicate pair")
        order_set.add(pair)

    for element in elements:
        if (element, element) not in order_set:
            raise CandidateParseError("order_pairs must contain every reflexive pair")
    for left, right in order_set:
        if left != right and (right, left) in order_set:
            raise CandidateParseError("order must be antisymmetric")
    for left, middle in order_set:
        for second_middle, right in order_set:
            if middle == second_middle and (left, right) not in order_set:
                raise CandidateParseError("order_pairs must be transitive")

    order_pairs = [
        [left, right]
        for left, right in sorted(
            order_set,
            key=lambda pair: (index[pair[0]], index[pair[1]]),
        )
    ]
    le = [[False] * size for _ in range(size)]
    for left, right in order_pairs:
        le[index[left]][index[right]] = True
    return mode, elements, order_pairs, le


def _lattice_derivation(
    elements: Sequence[Any],
    order_pairs: Sequence[Sequence[Any]],
    le: Sequence[Sequence[bool]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    size = len(elements)
    bottom_candidates = [
        candidate for candidate in range(size) if all(le[candidate][other] for other in range(size))
    ]
    top_candidates = [
        candidate for candidate in range(size) if all(le[other][candidate] for other in range(size))
    ]
    if len(bottom_candidates) != 1 or len(top_candidates) != 1:
        raise CandidateParseError("finite lattice must have a unique bottom and top")
    bottom = bottom_candidates[0]
    top = top_candidates[0]

    join = [[0] * size for _ in range(size)]
    meet = [[0] * size for _ in range(size)]
    for left in range(size):
        for right in range(size):
            upper = [
                candidate
                for candidate in range(size)
                if le[left][candidate] and le[right][candidate]
            ]
            joins = [
                candidate for candidate in upper if all(le[candidate][other] for other in upper)
            ]
            lower = [
                candidate
                for candidate in range(size)
                if le[candidate][left] and le[candidate][right]
            ]
            meets = [
                candidate for candidate in lower if all(le[other][candidate] for other in lower)
            ]
            if len(joins) != 1 or len(meets) != 1:
                raise CandidateParseError("order does not define a lattice")
            join[left][right] = joins[0]
            meet[left][right] = meets[0]

    covers = [[False] * size for _ in range(size)]
    for lower in range(size):
        for upper in range(size):
            if lower == upper or not le[lower][upper]:
                continue
            covers[lower][upper] = not any(
                middle != lower and middle != upper and le[lower][middle] and le[middle][upper]
                for middle in range(size)
            )

    atoms = [elements[upper] for upper in range(size) if covers[bottom][upper]]
    atoms.sort(key=_label_sort_key)
    join_irreducibles = [
        elements[upper]
        for upper in range(size)
        if sum(1 for lower in range(size) if covers[lower][upper]) == 1
    ]
    join_irreducibles.sort(key=_label_sort_key)

    complement_pair_total = _exact_integer(
        Fraction(size * (size + 1), 2),
        label="complement candidate count",
    )
    complements: list[list[Any]] = []
    complement_slots = 0
    for left in range(size):
        for right in range(left, size):
            complement_slots += 1
            if meet[left][right] == bottom and join[left][right] == top:
                pair = sorted(
                    (elements[left], elements[right]),
                    key=_label_sort_key,
                )
                complements.append(pair)
    complements.sort(key=lambda pair: (_label_sort_key(pair[0]), _label_sort_key(pair[1])))
    if complement_slots != complement_pair_total:
        raise CandidateParseError("complement enumeration has the wrong size")

    triple_total = _exact_integer(Fraction(size**3, 1), label="triple count")
    modular = True
    checked = 0
    for x in range(size):
        for y in range(size):
            for z in range(size):
                checked += 1
                if le[x][z]:
                    left_value = join[x][meet[y][z]]
                    right_value = meet[join[x][y]][z]
                    if left_value != right_value:
                        modular = False
                        break
            if not modular:
                break
        if not modular:
            break
    if modular and checked != triple_total:
        raise CandidateParseError("modular law check did not cover all triples")
    if checked > triple_total:
        raise CandidateParseError("modular law check exceeded its bound")

    distributive = True
    distributive_checked = 0
    for x in range(size):
        for y in range(size):
            for z in range(size):
                distributive_checked += 1
                left_value = join[x][meet[y][z]]
                right_value = meet[join[x][y]][join[x][z]]
                if left_value != right_value:
                    distributive = False
                    break
            if not distributive:
                break
        if not distributive:
            break
    if distributive and distributive_checked != triple_total:
        raise CandidateParseError("distributive law check did not cover all triples")
    if distributive_checked > triple_total:
        raise CandidateParseError("distributive law check exceeded its bound")

    join_table = [[elements[join[left][right]] for right in range(size)] for left in range(size)]
    meet_table = [[elements[meet[left][right]] for right in range(size)] for left in range(size)]
    answer = {
        "atoms": atoms,
        "join_irreducibles": join_irreducibles,
        "complements": complements,
        "modular": modular,
        "distributive": distributive,
        "join_table": join_table,
        "meet_table": meet_table,
    }
    steps = (
        step_text(
            "order_relations",
            elements=list(elements),
            order_pairs=[list(pair) for pair in order_pairs],
            bottom=elements[bottom],
            top=elements[top],
            join_table=join_table,
            meet_table=meet_table,
        ),
        step_text(
            "atoms_join_irreducibles",
            atoms=atoms,
            join_irreducibles=join_irreducibles,
        ),
        step_text("complement_pairs", complements=complements),
        step_text(
            "lattice_law_checks",
            modular=modular,
            distributive=distributive,
        ),
    )
    return answer, steps


@register_verifier
class FiniteModelVerifier(L3SpecVerifierBase):
    verifier_id = "msc03_finite_model_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        n, relation, formula = _parse_finite_model_spec(spec)
        return _finite_model_answer(n, relation, formula)


@register_verifier
class FiniteLatticeVerifier(L3SpecVerifierBase):
    verifier_id = "msc06_finite_lattice_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        _, elements, order_pairs, le = _parse_lattice_spec(spec)
        return _lattice_derivation(elements, order_pairs, le)
