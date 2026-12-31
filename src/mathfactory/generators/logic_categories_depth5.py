from __future__ import annotations

import random
from fractions import Fraction
from itertools import product
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text

_AUTOMATON_MAX_STATES = 12
_AUTOMATON_MAX_ALPHABET = 8
_AUTOMATON_MAX_WORD = 256
_LATTICE_MAX_ELEMENTS = 32
_CATEGORY_MAX_OBJECTS = 8
_CATEGORY_MAX_ELEMENTS = 8
_CATEGORY_MAX_MORPHISMS = 512
_CATEGORY_MAX_COMPOSITIONS = 20_000
_CATEGORY_MAX_QUERIES = 64

_AUTOMATON_FIELDS = [
    "dfa_trace",
    "accepted",
    "reachable_states",
    "minimal_state_count",
]
_HEYTING_FIELDS = [
    "meet_a_b",
    "join_a_b",
    "relative_pseudocomplement",
    "negation",
    "double_negation",
    "excluded_middle",
    "top",
    "bottom",
]
_CATEGORY_FIELDS = [
    "compositions",
    "morphism_classes",
    "initial_objects",
    "terminal_objects",
    "pullbacks",
]

_AUTOMATON_OUTPUT = (
    "Return a JSON object with exactly the keys dfa_trace, accepted, "
    "reachable_states, and minimal_state_count. dfa_trace lists the start state "
    "followed by the state after each input symbol, so its length is one more "
    "than the input word length. accepted is true exactly when the final state "
    "is accepting. reachable_states lists all states reachable from the start "
    "state, including the start state, in increasing numeric order. "
    "minimal_state_count is the number of blocks in the stable partition of the "
    "reachable states obtained by starting with accepting versus nonaccepting "
    "states and repeatedly refining by the vector of destination blocks."
)

_HEYTING_OUTPUT = (
    "Return a JSON object with exactly the keys meet_a_b, join_a_b, "
    "relative_pseudocomplement, negation, double_negation, excluded_middle, "
    "top, and bottom. meet_a_b and join_a_b are the greatest lower bound and "
    "least upper bound of a and b. The relative pseudocomplement a -> b is the "
    "greatest x satisfying meet(x,a) <= b. negation is a -> bottom, and "
    "double_negation is negation -> bottom. excluded_middle is true exactly "
    "when join(a,negation) equals top. top and bottom are the greatest and "
    "least elements of the whole lattice."
)

_CATEGORY_OUTPUT = (
    "Return a JSON object with exactly the keys compositions, "
    "morphism_classes, initial_objects, terminal_objects, and pullbacks. "
    "compositions contains one record for each queried pair (f,g) in "
    "composition_queries, in the stated query order, and including identities when "
    "queried. Each record has keys f, g, and composite, where composite is the "
    "image list of g after f, aligned with the listed element order of domain(f). "
    "morphism_classes records name, monic, epic, and iso for every morphism in "
    "input order; in this finite-set category monic means injective, epic means "
    "surjective, and iso means bijective. initial_objects lists objects with no "
    "elements, and terminal_objects lists objects with exactly one element. "
    "pullbacks follows the query order, with each record containing f, g, pairs, "
    "and cardinality. Here pairs lists every [x,y] with f(x) = g(y), sorted "
    "lexicographically by the displayed element order, and cardinality is the "
    "number of such pairs."
)


def _exact_integer(value: Fraction, *, label: str) -> int:
    if value.denominator != 1:
        raise ValueError(f"{label} must be integral")
    return value.numerator


def _label_sort_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, int) and not isinstance(value, bool):
        return (0, value)
    return (1, str(value))


def _math_set(values: list[Any]) -> str:
    if not values:
        return "∅"
    return "{" + ", ".join(str(value) for value in values) + "}"


def _image_tuple(values: list[Any]) -> str:
    if not values:
        return "()"
    if len(values) == 1:
        return f"({values[0]},)"
    return "(" + ", ".join(str(value) for value in values) + ")"


def _automaton_inputs(
    states: int | list[int],
    alphabet: list[str],
    transition_table: list[list[int]],
    start: int,
    accepting: list[int],
    input_word: str,
) -> dict[str, Any]:
    return {
        "states": states,
        "alphabet": alphabet,
        "transition_table": transition_table,
        "start": start,
        "accepting": accepting,
        "input_word": input_word,
    }


def _automaton_states(states_value: int | list[int]) -> list[int]:
    if isinstance(states_value, int) and not isinstance(states_value, bool):
        return list(range(states_value))
    return list(states_value)


def _automaton_analysis(
    states_value: int | list[int],
    alphabet: list[str],
    transition_table: list[list[int]],
    start: int,
    accepting: list[int],
    input_word: str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    states = _automaton_states(states_value)
    index = {state: position for position, state in enumerate(states)}
    rows = [[index[destination] for destination in row] for row in transition_table]
    accepting_set = {index[state] for state in accepting}

    current = index[start]
    trace = [start]
    for symbol in input_word:
        current = rows[current][alphabet.index(symbol)]
        trace.append(states[current])
    accepted = current in accepting_set

    reachable = {index[start]}
    pending = [index[start]]
    while pending:
        source = pending.pop()
        for destination in rows[source]:
            if destination not in reachable:
                reachable.add(destination)
                pending.append(destination)
    reachable_indices = sorted(reachable)
    reachable_states = sorted(states[position] for position in reachable_indices)

    accepting_block = [position for position in reachable_indices if position in accepting_set]
    nonaccepting_block = [
        position for position in reachable_indices if position not in accepting_set
    ]
    blocks = [block for block in (accepting_block, nonaccepting_block) if block]
    refinement_bound = _exact_integer(
        Fraction(len(reachable_indices) + 1),
        label="partition refinement bound",
    )
    rounds = 0
    while blocks and rounds <= refinement_bound:
        block_of: dict[int, int] = {}
        for block_index, block in enumerate(blocks):
            for state in block:
                block_of[state] = block_index
        groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        for state in reachable_indices:
            signature = (
                block_of[state],
                tuple(block_of[destination] for destination in rows[state]),
            )
            groups.setdefault(signature, []).append(state)
        refined = sorted(
            (sorted(group) for group in groups.values()),
            key=lambda block: block[0],
        )
        rounds += 1
        if len(refined) == len(blocks):
            blocks = refined
            break
        blocks = refined
    if rounds > refinement_bound:
        raise ValueError("partition refinement exceeded its bound")

    partition = [sorted(states[position] for position in block) for block in blocks]
    partition.sort(key=lambda block: _label_sort_key(block[0]) if block else (0, 0))
    answer = {
        "dfa_trace": trace,
        "accepted": accepted,
        "reachable_states": reachable_states,
        "minimal_state_count": len(blocks),
    }
    steps = (
        step_text(
            "execution_trace",
            input_word=input_word,
            dfa_trace=trace,
            accepted=accepted,
        ),
        step_text(
            "reachable_states",
            start=start,
            reachable_states=reachable_states,
        ),
        step_text(
            "myhill_nerode_minimization",
            reachable_state_count=len(reachable_states),
            minimal_state_count=len(blocks),
            partition=partition,
        ),
    )
    return answer, steps


def _automaton_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "finite_automaton",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_AUTOMATON_FIELDS),
        },
    }


def _automaton_symbolic(spec: dict[str, Any]) -> str:
    inputs = spec["inputs"]
    states = _automaton_states(inputs["states"])
    alphabet = inputs["alphabet"]
    rows = []
    for state, row in zip(states, inputs["transition_table"], strict=True):
        rows.append(f"state {state}: " + _image_tuple(row))
    return (
        "Let M = (Q, Σ, δ, q0, F) be a deterministic finite automaton. "
        f"The states, in table-row order, are {_math_set(states)}. "
        f"The alphabet, in table-column order, is {_math_set(alphabet)}. "
        "The transition table gives each destination state label directly: "
        + "; ".join(rows)
        + f". The start state is q0 = {inputs['start']}, and the accepting set is "
        f"F = {_math_set(inputs['accepting'])}. The input word is "
        f"w = {inputs['input_word']!r}. Execute M on w and determine the "
        f"reachable states and the minimized reachable-state count. {_AUTOMATON_OUTPUT}"
    )


def _automaton_word(spec: dict[str, Any]) -> str:
    inputs = spec["inputs"]
    states = _automaton_states(inputs["states"])
    alphabet = inputs["alphabet"]
    rows = []
    for state, row in zip(states, inputs["transition_table"], strict=True):
        rows.append(f"from {state} the destinations are {_image_tuple(row)}")
    accepting = _math_set(inputs["accepting"])
    return (
        "A token-processing machine has a finite state display and reads one "
        "input symbol at a time. Its states, in the order used by the transition "
        f"table, are {_math_set(states)}, and its alphabet, in column order, is "
        f"{_math_set(alphabet)}. Reading the current row and the next symbol "
        "gives the next state label: "
        + "; ".join(rows)
        + f". Processing begins in state {inputs['start']}; the accepting states "
        f"are {accepting}. The token string is {inputs['input_word']!r}. Report "
        "the full state visit, the acceptance decision, every state that can be "
        "reached from the initial state, and the number of states left after "
        f"merging equivalent reachable states. {_AUTOMATON_OUTPUT}"
    )


def _heyting_lattice_structure(
    elements: list[Any],
    order_pairs: list[list[Any]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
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
        raise ValueError("finite lattice must have unique bottom and top")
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

    triple_bound = _exact_integer(Fraction(size**3), label="distributivity bound")
    checked = 0
    for first in range(size):
        for second in range(size):
            for third in range(size):
                checked += 1
                if (
                    join[first][meet[second][third]]
                    != meet[join[first][second]][join[first][third]]
                ):
                    raise ValueError("generated lattice is not distributive")
    if checked != triple_bound:
        raise ValueError("distributivity check exceeded its bound")

    def relative_pseudocomplement(first: int, second: int) -> int:
        candidates = [candidate for candidate in range(size) if le[meet[candidate][first]][second]]
        maxima = [
            candidate
            for candidate in candidates
            if not any(other != candidate and le[candidate][other] for other in candidates)
        ]
        if len(maxima) != 1:
            raise ValueError("relative pseudocomplement is not a maximum")
        if not all(le[candidate][maxima[0]] for candidate in candidates):
            raise ValueError("relative pseudocomplement candidate is not greatest")
        return maxima[0]

    return {
        "elements": elements,
        "index": index,
        "le": le,
        "meet": meet,
        "join": join,
        "bottom": bottom,
        "top": top,
        "relative_pseudocomplement": relative_pseudocomplement,
    }


def _heyting_answer(
    elements: list[Any],
    order_pairs: list[list[Any]],
    a_label: Any,
    b_label: Any,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    structure = _heyting_lattice_structure(elements, order_pairs)
    index = structure["index"]
    meet = structure["meet"]
    join = structure["join"]
    bottom = structure["bottom"]
    top = structure["top"]
    pseudo = structure["relative_pseudocomplement"]

    a_index = index[a_label]
    b_index = index[b_label]
    relative = pseudo(a_index, b_index)
    negation = pseudo(a_index, bottom)
    double_negation = pseudo(negation, bottom)
    excluded_middle = join[a_index][negation] == top
    answer = {
        "meet_a_b": elements[meet[a_index][b_index]],
        "join_a_b": elements[join[a_index][b_index]],
        "relative_pseudocomplement": elements[relative],
        "negation": elements[negation],
        "double_negation": elements[double_negation],
        "excluded_middle": excluded_middle,
        "top": elements[top],
        "bottom": elements[bottom],
    }
    steps = (
        step_text(
            "order_extrema",
            bottom=elements[bottom],
            top=elements[top],
            meet_a_b=elements[meet[a_index][b_index]],
            join_a_b=elements[join[a_index][b_index]],
        ),
        step_text(
            "pseudocomplement_negation",
            relative_pseudocomplement=elements[relative],
            negation=elements[negation],
            double_negation=elements[double_negation],
        ),
        step_text(
            "excluded_middle",
            a=a_label,
            negation=elements[negation],
            join_a_negation=elements[join[a_index][negation]],
            top=elements[top],
            excluded_middle=excluded_middle,
        ),
    )
    return answer, steps


def _divisor_exponents(
    rng: random.Random,
    minimum: int,
    maximum: int,
) -> tuple[int, ...] | None:
    candidates: list[tuple[int, ...]] = []
    for factor_count in range(2, 5):
        for exponents in product(range(1, 5), repeat=factor_count):
            divisor_count = 1
            for exponent in exponents:
                divisor_count *= exponent + 1
            if minimum <= divisor_count <= maximum:
                candidates.append(exponents)
    if not candidates:
        return None
    return candidates[rng.randrange(len(candidates))]


def _base_lattice(
    rng: random.Random,
    difficulty: int,
) -> tuple[str, list[Any], set[tuple[Any, Any]]]:
    maximum = min(_LATTICE_MAX_ELEMENTS, 4 + 2 * difficulty)
    minimum = max(2, maximum - 5)
    mode = ("chain", "divisor", "product")[rng.randrange(3)]

    if mode == "chain":
        size = rng.randint(minimum, maximum)
        elements = list(range(size))
        order = {(left, right) for left in elements for right in elements if left <= right}
        return mode, elements, order

    if mode == "divisor":
        exponents = _divisor_exponents(rng, minimum, maximum)
        if exponents is None:
            size = rng.randint(minimum, maximum)
            elements = list(range(size))
            order = {(left, right) for left in elements for right in elements if left <= right}
            return "chain", elements, order
        primes = (2, 3, 5, 7)
        modulus = 1
        for prime, exponent in zip(primes, exponents, strict=False):
            modulus *= prime**exponent
        elements = [candidate for candidate in range(1, modulus + 1) if modulus % candidate == 0]
        order = {(left, right) for left in elements for right in elements if right % left == 0}
        return mode, elements, order

    candidates: list[tuple[int, ...]] = []
    for dimension in range(2, 5):
        for lengths in product(range(2, 6), repeat=dimension):
            size = 1
            for length in lengths:
                size *= length
            if minimum <= size <= maximum:
                candidates.append(lengths)
    if not candidates:
        size = rng.randint(minimum, maximum)
        elements = list(range(size))
        order = {(left, right) for left in elements for right in elements if left <= right}
        return "chain", elements, order
    lengths = candidates[rng.randrange(len(candidates))]
    elements = [tuple(point) for point in product(*(range(length) for length in lengths))]
    order = {
        (left, right)
        for left in elements
        for right in elements
        if all(a <= b for a, b in zip(left, right, strict=True))
    }
    return mode, elements, order


def _heyting_inputs(rng: random.Random, difficulty: int) -> tuple[dict[str, Any], str]:
    mode, base_elements, base_order = _base_lattice(rng, difficulty)
    shuffled_labels = list(range(len(base_elements)))
    rng.shuffle(shuffled_labels)
    relabeling = dict(zip(base_elements, shuffled_labels, strict=True))
    elements = [relabeling[element] for element in base_elements]
    rng.shuffle(elements)

    mapped_pairs = [[relabeling[left], relabeling[right]] for left, right in sorted(base_order)]
    rng.shuffle(mapped_pairs)
    if len(elements) == 1:
        a_label = b_label = elements[0]
    else:
        a_label, b_label = rng.sample(elements, 2)
        if rng.random() < 0.18:
            b_label = a_label
    inputs = {
        "elements": elements,
        "order_pairs": mapped_pairs,
        "a": a_label,
        "b": b_label,
    }
    return inputs, mode


def _heyting_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "heyting_lattice",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_HEYTING_FIELDS),
        },
    }


def _order_relation_text(order_pairs: list[list[Any]]) -> str:
    return "{" + ", ".join(f"({left},{right})" for left, right in order_pairs) + "}"


def _heyting_symbolic(spec: dict[str, Any]) -> str:
    inputs = spec["inputs"]
    return (
        "Let L be a finite distributive lattice with underlying set "
        f"{_math_set(inputs['elements'])} and order relation ≤ = "
        f"{_order_relation_text(inputs['order_pairs'])}. Thus (x,y) belongs to "
        "the displayed relation exactly when x ≤ y. The distinguished elements "
        f"are a = {inputs['a']} and b = {inputs['b']}. Compute their meet and "
        "join, the relative pseudocomplement and the two negations, and decide "
        f"whether the excluded-middle identity holds for a. {_HEYTING_OUTPUT}"
    )


def _heyting_word(spec: dict[str, Any]) -> str:
    inputs = spec["inputs"]
    return (
        "A finite system of access clearances has levels "
        f"{_math_set(inputs['elements'])}. One level is at most another exactly "
        "when the corresponding ordered pair occurs in the complete precedence "
        f"relation ≤ = {_order_relation_text(inputs['order_pairs'])}. For the "
        f"two clearances a = {inputs['a']} and b = {inputs['b']}, find their "
        "greatest common lower bound and least common upper bound, the largest "
        "level x for which meet(x,a) is below b, the negation and double "
        "negation of a, and whether a joined with its negation reaches the top "
        f"clearance. {_HEYTING_OUTPUT}"
    )


def _category_mapping_text(mapping: list[Any]) -> str:
    return _image_tuple(mapping)


def _category_compose(
    first: dict[str, Any],
    second: dict[str, Any],
) -> list[Any]:
    second_images = {
        element: image
        for element, image in zip(
            second["domain_elements"],
            second["mapping"],
            strict=True,
        )
    }
    return [second_images[image] for image in first["mapping"]]


def _category_analysis(
    objects: list[dict[str, Any]],
    morphisms: list[dict[str, Any]],
    pullback_queries: list[list[str]],
    composition_queries: list[list[str]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    object_by_name = {obj["name"]: obj for obj in objects}
    morphism_by_name = {morphism["name"]: morphism for morphism in morphisms}
    morphisms = [
        {
            **morphism,
            "domain_elements": object_by_name[morphism["domain"]]["elements"],
            "codomain_elements": object_by_name[morphism["codomain"]]["elements"],
        }
        for morphism in morphisms
    ]
    morphism_by_name = {morphism["name"]: morphism for morphism in morphisms}

    compositions: list[dict[str, Any]] = []
    for first_name, second_name in composition_queries:
        first = morphism_by_name[first_name]
        second = morphism_by_name[second_name]
        if first["codomain"] != second["domain"]:
            raise ValueError("composition query has incompatible domain/codomain")
        compositions.append(
            {
                "f": first_name,
                "g": second_name,
                "composite": _category_compose(first, second),
            }
        )

    morphism_classes: list[dict[str, Any]] = []
    for target in morphisms:
        monic = len(set(target["mapping"])) == len(target["domain_elements"])
        epic = set(target["mapping"]) == set(target["codomain_elements"])
        morphism_classes.append(
            {
                "name": target["name"],
                "monic": monic,
                "epic": epic,
                "iso": monic and epic,
            }
        )

    initial_objects = [candidate["name"] for candidate in objects if not candidate["elements"]]
    terminal_objects = [
        candidate["name"] for candidate in objects if len(candidate["elements"]) == 1
    ]

    pullbacks: list[dict[str, Any]] = []
    for first_name, second_name in pullback_queries:
        first = morphism_by_name[first_name]
        second = morphism_by_name[second_name]
        if first["codomain"] != second["codomain"]:
            raise ValueError("pullback query morphisms need a common codomain")
        first_images = dict(zip(first["domain_elements"], first["mapping"], strict=True))
        second_images = dict(zip(second["domain_elements"], second["mapping"], strict=True))
        pairs = [
            [left, right]
            for left in first["domain_elements"]
            for right in second["domain_elements"]
            if first_images[left] == second_images[right]
        ]
        pairs.sort(
            key=lambda pair: (
                _label_sort_key(pair[0]),
                _label_sort_key(pair[1]),
            )
        )
        pullbacks.append(
            {
                "f": first_name,
                "g": second_name,
                "pairs": pairs,
                "cardinality": len(pairs),
            }
        )

    answer = {
        "compositions": compositions,
        "morphism_classes": morphism_classes,
        "initial_objects": initial_objects,
        "terminal_objects": terminal_objects,
        "pullbacks": pullbacks,
    }
    steps = (
        step_text("composition_table", compositions=compositions),
        step_text(
            "morphism_classification",
            morphism_classes=morphism_classes,
        ),
        step_text(
            "universal_objects_pullbacks",
            initial_objects=initial_objects,
            terminal_objects=terminal_objects,
            pullbacks=pullbacks,
        ),
    )
    return answer, steps


def _category_inputs(
    rng: random.Random,
    difficulty: int,
) -> dict[str, Any]:
    max_central_size = min(5, 1 + max(1, difficulty // 2))
    central_size = rng.randint(2, max_central_size)
    object_rows: list[tuple[str, list[int]]] = [
        ("A", []),
        ("B", [0]),
        ("C", list(range(central_size))),
    ]
    extra_limit = min(2, difficulty // 3)
    for extra_index in range(rng.randint(0, extra_limit)):
        size = rng.randint(2, max_central_size)
        object_rows.append((chr(ord("D") + extra_index), list(range(size))))
    objects = [{"name": name, "elements": elements} for name, elements in object_rows]

    morphisms: list[dict[str, Any]] = []
    signatures: dict[tuple[str, str, tuple[Any, ...]], str] = {}

    def add_morphism(
        name: str,
        domain: str,
        codomain: str,
        mapping: list[Any],
    ) -> str:
        signature = (domain, codomain, tuple(mapping))
        if signature in signatures:
            return signatures[signature]
        if any(morphism["name"] == name for morphism in morphisms):
            raise ValueError("duplicate morphism name")
        signatures[signature] = name
        morphisms.append(
            {
                "name": name,
                "domain": domain,
                "codomain": codomain,
                "mapping": list(mapping),
            }
        )
        return name

    empty_object = "A"
    terminal_object = "B"
    central_object = "C"
    for obj in objects:
        add_morphism(
            f"id_{obj['name']}",
            obj["name"],
            obj["name"],
            list(obj["elements"]),
        )
    for obj in objects:
        add_morphism(f"from_empty_{obj['name']}", empty_object, obj["name"], [])
    for obj in objects:
        add_morphism(
            f"to_terminal_{obj['name']}",
            obj["name"],
            terminal_object,
            [0] * len(obj["elements"]),
        )

    central_nonidentity: list[str] = []
    for value in range(central_size):
        central_nonidentity.append(
            add_morphism(
                f"constant_{central_object}_{value}",
                central_object,
                central_object,
                [value] * central_size,
            )
        )
    if central_size >= 2:
        swap = list(range(central_size))
        swap[0], swap[1] = swap[1], swap[0]
        central_nonidentity.append(
            add_morphism(f"swap_{central_object}", central_object, central_object, swap)
        )

    for value in range(central_size):
        add_morphism(
            f"point_{central_object}_{value}",
            terminal_object,
            central_object,
            [value],
        )
    for obj in objects:
        if obj["name"] in {empty_object, terminal_object, central_object}:
            continue
        extra_size = len(obj["elements"])
        for value in range(extra_size):
            add_morphism(
                f"constant_{obj['name']}_{value}",
                obj["name"],
                obj["name"],
                [value] * extra_size,
            )
        if extra_size >= 2:
            extra_swap = list(range(extra_size))
            extra_swap[0], extra_swap[1] = extra_swap[1], extra_swap[0]
            add_morphism(
                f"swap_{obj['name']}",
                obj["name"],
                obj["name"],
                extra_swap,
            )
        for value in range(central_size):
            add_morphism(
                f"constant_{obj['name']}_to_{central_object}_{value}",
                obj["name"],
                central_object,
                [value] * extra_size,
            )

    by_codomain: dict[str, list[str]] = {}
    for morphism in morphisms:
        by_codomain.setdefault(morphism["codomain"], []).append(morphism["name"])
    candidates = [
        [first, second] for names in by_codomain.values() for first in names for second in names
    ]
    composable = [
        [first["name"], second["name"]]
        for first in morphisms
        for second in morphisms
        if first["codomain"] == second["domain"]
    ]
    composition_count = min(len(composable), rng.randint(6, 8))
    composition_queries = rng.sample(composable, composition_count)
    query_limit = min(len(candidates), 2 + difficulty // 2)
    queries: list[list[str]] = []

    def add_query(first: str, second: str) -> None:
        pair = [first, second]
        if pair in candidates and pair not in queries and len(queries) < query_limit:
            queries.append(pair)

    if central_nonidentity:
        first = rng.choice(central_nonidentity)
        second = rng.choice(central_nonidentity)
        add_query(first, second)
        add_query(f"id_{central_object}", first)
    terminal_sources = [
        morphism["name"]
        for morphism in morphisms
        if morphism["codomain"] == terminal_object and morphism["domain"] != terminal_object
    ]
    if len(terminal_sources) >= 2:
        add_query(terminal_sources[0], terminal_sources[1])
    while len(queries) < query_limit:
        add_query(*candidates[rng.randrange(len(candidates))])
    if not queries:
        raise ValueError("no pullback queries available")
    rng.shuffle(queries)

    return {
        "objects": objects,
        "morphisms": morphisms,
        "pullback_queries": queries,
        "composition_queries": composition_queries,
    }


def _category_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "finite_category",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_CATEGORY_FIELDS),
        },
    }


def _category_problem_text(
    spec: dict[str, Any],
    *,
    word: bool,
) -> str:
    inputs = spec["inputs"]
    objects = inputs["objects"]
    morphisms = inputs["morphisms"]
    object_text = "; ".join(f"{obj['name']} = {_math_set(obj['elements'])}" for obj in objects)
    morphism_text = "; ".join(
        f"{morphism['name']} : {morphism['domain']} -> {morphism['codomain']} "
        f"with image tuple {_category_mapping_text(morphism['mapping'])}"
        for morphism in morphisms
    )
    query_text = ", ".join(f"({first},{second})" for first, second in inputs["pullback_queries"])
    composition_text = ", ".join(
        f"({first},{second})" for first, second in inputs["composition_queries"]
    )
    if word:
        opening = (
            "A data-processing system consists of finite datasets and "
            "transformations between them, and the transformations are closed "
            "under composition. The datasets are "
            f"{object_text}. Each transformation is listed with an image tuple "
            "aligned to the element order of its source dataset: "
            f"{morphism_text}. "
        )
    else:
        opening = (
            "Let C be the finite category presented by the following finite "
            f"sets and functions. The objects are {object_text}. The morphisms "
            "are listed below; each image tuple is aligned with the stated "
            f"element order of its domain: {morphism_text}. "
        )
    return (
        opening + "Composition records use the convention that (f,g) means first apply "
        f"f and then apply g. For the composition queries {composition_text}, "
        "compute the composite of each queried pair; for the pullback queries "
        f"{query_text}, compute the categorical morphism classifications, "
        f"universal objects, and fibered products. {_CATEGORY_OUTPUT}"
    )


@register_generator
class FiniteAutomatonGenerator(L3SpecGenerator):
    generator_id = "msc03_automata_language_v1"
    verifier_id = "msc03_automata_language_verifier_v1"
    msc_codes = ("03D05",)
    msc_primary = "03"
    branch_name = "finite_automaton"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc03_automata_language_family"
    seed_scope = "msc03_automata_language_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        max_base_states = min(9, 2 + (difficulty + 1) // 2)
        min_base_states = max(1, max_base_states - 3)
        base_count = rng.randint(min_base_states, max_base_states)
        total_states = base_count + 1
        max_alphabet = min(4, 1 + difficulty // 2)
        symbol_pool = "ab" if rng.random() < 0.5 else "abcd"
        alphabet_size = rng.randint(1, min(max_alphabet, len(symbol_pool)))
        alphabet = rng.sample(list(symbol_pool), alphabet_size)

        table = [[rng.randrange(base_count) for _ in alphabet] for _ in range(base_count)]
        for state in range(base_count - 1):
            table[state][rng.randrange(alphabet_size)] = state + 1
        accepting_flags = [rng.random() < 0.5 for _ in range(base_count)]
        if base_count >= 2:
            accepting_flags[1] = not accepting_flags[0]

        clone = base_count
        if base_count == 1:
            table[0] = [clone] * alphabet_size
            table.append([clone] * alphabet_size)
        else:
            clone_row = list(table[0])
            table.append(clone_row)
            terminal = base_count - 1
            table[terminal][rng.randrange(alphabet_size)] = clone
        accepting_flags.append(accepting_flags[0])

        if rng.random() < 0.5:
            states_value: int | list[int] = total_states
            row_order = list(range(total_states))
        else:
            states_value = list(range(total_states))
            row_order = list(range(total_states))
        transition_table = [list(table[state]) for state in row_order]
        accepting = [state for state, accepted in enumerate(accepting_flags) if accepted]
        max_word = min(_AUTOMATON_MAX_WORD, 4 + 2 * difficulty)
        min_word = 0 if difficulty < 3 else 2
        word_length = rng.randint(min_word, max_word)
        input_word = "".join(rng.choice(alphabet) for _ in range(word_length))
        inputs = _automaton_inputs(
            states_value,
            alphabet,
            transition_table,
            0,
            accepting,
            input_word,
        )
        spec = _automaton_spec(inputs)
        answer, steps = _automaton_analysis(
            states_value,
            alphabet,
            transition_table,
            0,
            accepting,
            input_word,
        )
        if answer["minimal_state_count"] >= len(answer["reachable_states"]):
            raise ValueError("automaton did not receive a nontrivial minimization")
        structure_key = "finite_automaton:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _automaton_symbolic(spec)


@register_generator
class FiniteAutomatonWordProblemGenerator(FiniteAutomatonGenerator):
    generator_id = "msc03_automata_language_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _automaton_word(spec)


@register_generator
class HeytingLatticeGenerator(L3SpecGenerator):
    generator_id = "msc06_heyting_lattice_v1"
    verifier_id = "msc06_heyting_lattice_verifier_v1"
    msc_codes = ("06D20",)
    msc_primary = "06"
    branch_name = "heyting_lattice"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc06_heyting_lattice_family"
    seed_scope = "msc06_heyting_lattice_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs, mode = _heyting_inputs(rng, difficulty)
        spec = _heyting_spec(inputs)
        answer, steps = _heyting_answer(
            inputs["elements"],
            inputs["order_pairs"],
            inputs["a"],
            inputs["b"],
        )
        structure_key = "heyting_lattice:" + json_answer({"construction": mode, **inputs})
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _heyting_symbolic(spec)


@register_generator
class HeytingLatticeWordProblemGenerator(HeytingLatticeGenerator):
    generator_id = "msc06_heyting_lattice_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _heyting_word(spec)


@register_generator
class FiniteCategoryGenerator(L3SpecGenerator):
    generator_id = "msc18_finite_category_v1"
    verifier_id = "msc18_finite_category_verifier_v1"
    msc_codes = ("18A30",)
    msc_primary = "18"
    branch_name = "finite_category"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    answer_format = "json"
    structure_family = "msc18_finite_category_family"
    seed_scope = "msc18_finite_category_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        inputs = _category_inputs(rng, difficulty)
        spec = _category_spec(inputs)
        answer, steps = _category_analysis(
            inputs["objects"],
            inputs["morphisms"],
            inputs["pullback_queries"],
            inputs["composition_queries"],
        )
        structure_key = "finite_category:" + json_answer(inputs)
        return spec, json_answer(answer), steps, structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        return _category_problem_text(spec, word=False)


@register_generator
class FiniteCategoryWordProblemGenerator(FiniteCategoryGenerator):
    generator_id = "msc18_finite_category_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        return _category_problem_text(spec, word=True)
