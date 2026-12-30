from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text
from .wave2_common import fraction_text

_MAX_FINITE_MODEL_DOMAIN = 8
_FINITE_MODEL_FORMULAS = ("all_exists", "exists_forall", "all_unique")
_FINITE_MODEL_ANSWER_FIELDS = ["formula", "truth", "witness_count", "witnesses"]

_MAX_LATTICE_ELEMENTS = 16
_LATTICE_MODES = ("boolean", "chain", "diamond", "pentagon")
_LATTICE_ANSWER_FIELDS = [
    "atoms",
    "join_irreducibles",
    "complements",
    "modular",
    "distributive",
    "join_table",
    "meet_table",
]

_MODE_SEMANTICS = {
    "all_exists": (
        "forall x exists y R(x,y): for every domain element x there is at least "
        "one y such that R(x,y)"
    ),
    "exists_forall": (
        "exists x forall y R(x,y): some domain element x satisfies R(x,y) for "
        "every y in the domain, including y = x"
    ),
    "all_unique": (
        "forall x exists unique y R(x,y): every domain element x has exactly one y such that R(x,y)"
    ),
}

_FINITE_MODEL_OUTPUT_CONVENTION = (
    "Return a JSON object with exactly the keys formula, truth, witness_count, "
    "and witnesses. formula must be the stated mode string, truth is a JSON "
    "boolean, and witness_count is a nonnegative integer. For all_exists, "
    "outdegree(x) is the number of y with R(x,y); truth means every outdegree "
    "is positive; witness_count is the product of the outdegrees over all x, "
    "which counts all Skolem choice functions; if truth holds, witnesses is the "
    "list [y_0,y_1,...,y_{n-1}] where y_x is the least y with R(x,y), and if "
    "truth fails witnesses is []. For exists_forall, truth means some x has "
    "R(x,y) for every y; witness_count is the number of such x; witnesses is "
    "the increasing list of all such x. For all_unique, truth means every x "
    "has exactly one outgoing y; witness_count is 1 when truth holds and 0 "
    "otherwise; if truth holds witnesses is the list of [x,y] pairs with one "
    "pair per x ordered by x, and otherwise witnesses is []."
)

_LATTICE_OUTPUT_CONVENTION = (
    "Return a JSON object with exactly the keys atoms, join_irreducibles, "
    "complements, modular, distributive, join_table, and meet_table. The "
    "bottom is the unique least element and the top is the unique greatest "
    "element. An element b covers a when a < b and there is no c with a < c < b. "
    "atoms lists the elements covering bottom, sorted by label. "
    "join_irreducibles lists the elements covering exactly one element, sorted "
    "by label. complements lists every unordered pair [a,b] with "
    "meet(a,b) = bottom and join(a,b) = top, including [a,a] when applicable; "
    "each pair is written in increasing label order and the list is sorted "
    "lexicographically by labels with no duplicates. modular is true "
    "exactly when x <= z implies x join (y meet z) = (x join y) meet z for all "
    "x,y,z. distributive is true exactly when x join (y meet z) = (x join y) "
    "meet (x join z) for all x,y,z. join_table and meet_table are square "
    "matrices indexed by elements-list order, whose [i][j] entries are the "
    "join and meet of elements[i] and elements[j]."
)

_LATTICE_MODE_DESCRIPTIONS = {
    "boolean": "a Boolean subset lattice",
    "chain": "a finite chain",
    "diamond": "the five-element diamond lattice M3",
    "pentagon": "the five-element pentagon lattice N5",
}


def _exact_integer(value: Fraction, *, label: str) -> int:
    if value.denominator != 1:
        raise ValueError(f"{label} must be integral, got {fraction_text(value)}")
    return value.numerator


def _label_sort_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (0, value)
    return (1, str(value))


def _relation_matrix(n: int, relation: list[tuple[int, int]]) -> list[list[int]]:
    matrix = [[0] * n for _ in range(n)]
    for x, y in relation:
        matrix[x][y] = 1
    return matrix


def _finite_model_answer(
    n: int,
    relation: list[tuple[int, int]],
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
        raise ValueError(f"unknown finite-model formula: {formula}")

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


def _random_relation(
    rng: random.Random,
    n: int,
    formula: str,
    difficulty: int,
) -> list[tuple[int, int]]:
    probability = min(0.15 + 0.05 * (difficulty - 1), 0.70)
    relation = {(x, y) for x in range(n) for y in range(n) if rng.random() < probability}
    planted = rng.randrange(2) == 0

    if formula == "all_exists":
        if planted:
            for x in range(n):
                relation.add((x, rng.randrange(n)))
        else:
            missing_row = rng.randrange(n)
            relation = {pair for pair in relation if pair[0] != missing_row}
    elif formula == "exists_forall":
        if planted:
            full_row = rng.randrange(n)
            relation.update((full_row, y) for y in range(n))
        else:
            for x in range(n):
                relation.discard((x, rng.randrange(n)))
    else:
        # A true all_unique relation is exactly a function graph. Build one
        # directly, then either keep it or break exactly one row.
        relation = {(x, rng.randrange(n)) for x in range(n)}
        if not planted:
            broken_row = rng.randrange(n)
            if n == 1:
                relation.clear()
            elif rng.randrange(2) == 0:
                current = next(y for x, y in relation if x == broken_row)
                extra = rng.randrange(n - 1)
                if extra >= current:
                    extra += 1
                relation.add((broken_row, extra))
            else:
                relation = {pair for pair in relation if pair[0] != broken_row}

    return sorted(relation)


def _finite_model_inputs(
    rng: random.Random,
    difficulty: int,
) -> dict[str, Any]:
    n = min(1 + difficulty, _MAX_FINITE_MODEL_DOMAIN)
    formula = _FINITE_MODEL_FORMULAS[rng.randrange(len(_FINITE_MODEL_FORMULAS))]
    relation = _random_relation(rng, n, formula, difficulty)
    return {
        "n": n,
        "formula": formula,
        "relation": [[x, y] for x, y in relation],
    }


def _finite_model_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "finite_model",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_FINITE_MODEL_ANSWER_FIELDS),
        },
    }


def _relation_text(relation: list[list[int]]) -> str:
    if not relation:
        return "R is the empty relation."
    pairs = ", ".join(f"({x},{y})" for x, y in relation)
    return f"R = {{{pairs}}}."


def _finite_model_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    n = inputs["n"]
    formula = inputs["formula"]
    relation = inputs["relation"]
    if word:
        opening = (
            f"A research team has {n} members labelled 0 through {n - 1}. "
            "A directed endorsement relation R is recorded between members; "
            "R(x,y) means member x directly endorses member y. "
            f"{_relation_text(relation)} "
        )
    else:
        opening = (
            f"Let D = {{0,1,...,{n - 1}}} be a finite domain with a binary "
            f"relation R on D. {_relation_text(relation)} "
        )
    semantics = (
        f"The formula mode is {formula!r}, meaning {_MODE_SEMANTICS[formula]}. "
        f"The domain size is n = {n}, with the usual numeric order "
        f"0 < 1 < ... < {n - 1}. "
        f"{_FINITE_MODEL_OUTPUT_CONVENTION}"
    )
    return opening + semantics


def _transitive_closure(
    elements: list[int],
    covers: list[tuple[int, int]],
) -> set[tuple[int, int]]:
    reachable: dict[int, set[int]] = {element: {element} for element in elements}
    for lower, upper in covers:
        reachable[lower].add(upper)
    changed = True
    while changed:
        changed = False
        for element in elements:
            expanded = set(reachable[element])
            for reached in tuple(expanded):
                expanded.update(reachable[reached])
            if expanded != reachable[element]:
                reachable[element] = expanded
                changed = True
    return {(lower, upper) for lower in elements for upper in elements if upper in reachable[lower]}


def _canonical_lattice(mode: str, size: int) -> tuple[list[int], set[tuple[int, int]]]:
    if mode == "boolean":
        elements = list(range(1 << size))
        order = {(left, right) for left in elements for right in elements if left & right == left}
        return elements, order
    if mode == "chain":
        elements = list(range(size))
        return elements, {(left, right) for left in elements for right in elements if left <= right}
    if mode == "diamond":
        # 0 is bottom, 1,2,3 are the three atoms, and 4 is top.
        elements = list(range(5))
        order = {(element, element) for element in elements}
        order.update((0, element) for element in elements)
        order.update((element, 4) for element in elements)
        return elements, order
    if mode == "pentagon":
        # Hasse diagram: 0 < 1 < 2 < 4 and 0 < 3 < 4.
        elements = list(range(5))
        return elements, _transitive_closure(
            elements,
            [(0, 1), (1, 2), (2, 4), (0, 3), (3, 4)],
        )
    raise ValueError(f"unknown finite-lattice mode: {mode}")


def _relabel_lattice(
    rng: random.Random,
    base_elements: list[int],
    base_order: set[tuple[int, int]],
    *,
    relabel_labels: bool,
) -> tuple[list[int], list[list[int]]]:
    if relabel_labels:
        labels = list(range(len(base_elements)))
        rng.shuffle(labels)
        relabeling = dict(zip(base_elements, labels, strict=True))
    else:
        relabeling = {element: element for element in base_elements}
    # The label permutation gives a random relabelling, and presenting the
    # elements in another random order adds a second independent permutation.
    elements = list(relabeling[element] for element in base_elements)
    rng.shuffle(elements)
    position = {element: index for index, element in enumerate(elements)}
    order_pairs = sorted(
        ([relabeling[left], relabeling[right]] for left, right in base_order),
        key=lambda pair: (position[pair[0]], position[pair[1]]),
    )
    return elements, order_pairs


def _lattice_answer(
    elements: list[int],
    order_pairs: list[list[int]],
) -> tuple[dict[str, Any], tuple[str, ...], int, int]:
    index = {element: position for position, element in enumerate(elements)}
    size = len(elements)
    le = [[False] * size for _ in range(size)]
    for left, right in order_pairs:
        le[index[left]][index[right]] = True

    bottom_candidates = [
        candidate for candidate in range(size) if all(le[candidate][other] for other in range(size))
    ]
    top_candidates = [
        candidate for candidate in range(size) if all(le[other][candidate] for other in range(size))
    ]
    if len(bottom_candidates) != 1 or len(top_candidates) != 1:
        raise ValueError("finite lattice must have a unique bottom and top")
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
                raise ValueError("order does not define a lattice")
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

    complements: list[list[int]] = []
    for left in range(size):
        for right in range(left, size):
            if meet[left][right] == bottom and join[left][right] == top:
                pair = sorted(
                    (elements[left], elements[right]),
                    key=_label_sort_key,
                )
                complements.append(pair)
    complements.sort(key=lambda pair: (_label_sort_key(pair[0]), _label_sort_key(pair[1])))

    triple_total = _exact_integer(Fraction(size**3, 1), label="triple count")
    checked = 0
    modular = True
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
    if modular:
        if checked != triple_total:
            raise ValueError("modular law check did not cover all triples")
    elif checked > triple_total:
        raise ValueError("modular law check exceeded its bound")
    if distributive and distributive_checked != triple_total:
        raise ValueError("distributive law check did not cover all triples")
    if distributive_checked > triple_total:
        raise ValueError("distributive law check exceeded its bound")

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
            elements=elements,
            order_pairs=order_pairs,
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
    return answer, steps, bottom, top


def _lattice_inputs(rng: random.Random, difficulty: int) -> dict[str, Any]:
    mode = _LATTICE_MODES[rng.randrange(len(_LATTICE_MODES))]
    if mode == "boolean":
        max_bits = min(4, 1 + difficulty // 2)
        min_bits = max(1, max_bits - 1)
        size = rng.randint(min_bits, max_bits)
    elif mode == "chain":
        max_elements = min(_MAX_LATTICE_ELEMENTS, 6 + difficulty)
        min_elements = max(2, max_elements - 4)
        size = rng.randint(min_elements, max_elements)
    else:
        size = 5
    base_elements, base_order = _canonical_lattice(mode, size)
    elements, order_pairs = _relabel_lattice(
        rng,
        base_elements,
        base_order,
        relabel_labels=mode in {"diamond", "pentagon"},
    )
    return {
        "mode": mode,
        "elements": elements,
        "order_pairs": order_pairs,
    }


def _lattice_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "finite_lattice",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_LATTICE_ANSWER_FIELDS),
        },
    }


def _order_pairs_text(order_pairs: list[list[int]]) -> str:
    return "{" + ", ".join(f"[{left},{right}]" for left, right in order_pairs) + "}"


def _lattice_prompt(spec: dict[str, Any], *, word: bool) -> str:
    inputs = spec["inputs"]
    mode = inputs["mode"]
    elements = inputs["elements"]
    order_pairs = inputs["order_pairs"]
    element_text = ", ".join(str(element) for element in elements)
    order_text = _order_pairs_text(order_pairs)
    description = _LATTICE_MODE_DESCRIPTIONS[mode]
    if word:
        opening = (
            f"A finite hierarchy of access levels has elements {element_text}. "
            f"Its precedence order is {description} after relabelling. The "
            f"complete list of order pairs [a,b] meaning a <= b is {order_text}. "
        )
    else:
        opening = (
            f"Let L = {{{element_text}}} be a finite lattice with order <=. "
            f"The order is {description} after relabelling. The complete list "
            f"of order pairs [a,b] meaning a <= b is {order_text}. "
        )
    semantics = (
        "Every listed pair includes all reflexive and transitive consequences; "
        "an unlisted pair is not ordered. Use join for least upper bound and "
        "meet for greatest lower bound. "
        f"{_LATTICE_OUTPUT_CONVENTION}"
    )
    return opening + semantics


@register_generator
class FiniteModelGenerator(L3SpecGenerator):
    generator_id = "msc03_finite_model_v1"
    verifier_id = "msc03_finite_model_verifier_v1"
    msc_codes = ("03C13",)
    msc_primary = "03"
    branch_name = "finite_model"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc03_finite_model_family"
    seed_scope = "msc03_finite_model_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _finite_model_inputs(rng, difficulty)
        spec = _finite_model_spec(inputs)
        answer, steps = _finite_model_answer(
            inputs["n"],
            [tuple(pair) for pair in inputs["relation"]],
            inputs["formula"],
        )
        relation_key = ";".join(f"{left},{right}" for left, right in inputs["relation"])
        structure_key = (
            f"finite_model:n={inputs['n']}:formula={inputs['formula']}"
            f":relation={relation_key or 'empty'}"
        )
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _finite_model_prompt(spec, word=False)


@register_generator
class FiniteModelWordProblemGenerator(FiniteModelGenerator):
    generator_id = "msc03_finite_model_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _finite_model_prompt(spec, word=True)


@register_generator
class FiniteLatticeGenerator(L3SpecGenerator):
    generator_id = "msc06_finite_lattice_v1"
    verifier_id = "msc06_finite_lattice_verifier_v1"
    msc_codes = ("06B05",)
    msc_primary = "06"
    branch_name = "finite_lattice"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc06_finite_lattice_family"
    seed_scope = "msc06_finite_lattice_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _lattice_inputs(rng, difficulty)
        spec = _lattice_spec(inputs)
        answer, steps, _, _ = _lattice_answer(
            inputs["elements"],
            inputs["order_pairs"],
        )
        structure_key = "finite_lattice:" + json_answer(
            {
                "mode": inputs["mode"],
                "elements": inputs["elements"],
                "order_pairs": inputs["order_pairs"],
            }
        )
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _lattice_prompt(spec, word=False)


@register_generator
class FiniteLatticeWordProblemGenerator(FiniteLatticeGenerator):
    generator_id = "msc06_finite_lattice_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _lattice_prompt(spec, word=True)
