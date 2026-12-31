from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text

_AUTOMATON_MAX_STATES = 12
_AUTOMATON_MAX_ALPHABET = 8
_AUTOMATON_MAX_WORD = 256
_LATTICE_MAX_ELEMENTS = 32
_CATEGORY_MAX_OBJECTS = 8
_CATEGORY_MAX_ELEMENTS = 8
_CATEGORY_MAX_MORPHISMS = 512
_CATEGORY_MAX_COMPOSITIONS = 20_000
_CATEGORY_MAX_QUERIES = 64
_MAX_LABEL_MAGNITUDE = 1_000_000
_MISSING = object()


def _exact_integer(value: Fraction, *, label: str) -> int:
    if value.denominator != 1:
        raise CandidateParseError(f"{label} must be integral")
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


def _safe_label(value: object, *, label: str) -> int | str:
    if isinstance(value, bool):
        raise CandidateParseError(f"{label} must be an integer or string label")
    if isinstance(value, int):
        if abs(value) > _MAX_LABEL_MAGNITUDE:
            raise CandidateParseError(f"{label} is too large")
        return value
    if isinstance(value, str):
        if not value or len(value) > 64 or any(ord(character) < 32 for character in value):
            raise CandidateParseError(f"{label} must be a short nonempty string")
        return value
    raise CandidateParseError(f"{label} must be an integer or string label")


def _safe_name(value: object, *, label: str) -> str:
    if not isinstance(value, str):
        raise CandidateParseError(f"{label} must be a string")
    if not value or len(value) > 48 or any(ord(character) < 32 for character in value):
        raise CandidateParseError(f"{label} must be a short nonempty name")
    return value


def _require_inputs(spec: Mapping[str, Any], task_type: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    if spec.get("spec_version") != 1 or isinstance(spec.get("spec_version"), bool):
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != task_type:
        raise CandidateParseError(f"unexpected task_type for {task_type} verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")
    return inputs


def _parse_automaton_states(
    inputs: Mapping[str, Any],
) -> tuple[list[Any], int | list[Any]]:
    raw_states = inputs.get("states", _MISSING)
    raw_n = inputs.get("n", _MISSING)
    if raw_states is _MISSING:
        if raw_n is _MISSING:
            raise CandidateParseError("automaton requires states or n")
        count = _bounded_int(
            raw_n,
            minimum=1,
            maximum=_AUTOMATON_MAX_STATES,
            label="state count",
        )
        return list(range(count)), count
    if isinstance(raw_states, bool):
        raise CandidateParseError("states must be a count or a state list")
    if isinstance(raw_states, int):
        count = _bounded_int(
            raw_states,
            minimum=1,
            maximum=_AUTOMATON_MAX_STATES,
            label="state count",
        )
        states = list(range(count))
        states_value: int | list[Any] = count
    elif isinstance(raw_states, list):
        if not 1 <= len(raw_states) <= _AUTOMATON_MAX_STATES:
            raise CandidateParseError("state list length is out of bounds")
        states = []
        seen: set[Any] = set()
        for position, raw_state in enumerate(raw_states):
            state = _safe_label(raw_state, label=f"states[{position}]")
            if state in seen:
                raise CandidateParseError("automaton state labels must be distinct")
            seen.add(state)
            states.append(state)
        states_value = list(states)
    else:
        raise CandidateParseError("states must be a count or a state list")
    if raw_n is not _MISSING:
        count = _bounded_int(
            raw_n,
            minimum=1,
            maximum=_AUTOMATON_MAX_STATES,
            label="n",
        )
        if count != len(states):
            raise CandidateParseError("n does not match the state list")
    return states, states_value


def _parse_automaton_spec(
    spec: Mapping[str, Any],
) -> tuple[
    int | list[Any],
    list[str],
    list[list[Any]],
    Any,
    list[Any],
    str,
]:
    inputs = _require_inputs(spec, "finite_automaton")
    states, states_value = _parse_automaton_states(inputs)
    state_index = {state: position for position, state in enumerate(states)}

    raw_alphabet = inputs.get("alphabet")
    if not isinstance(raw_alphabet, list) or not 1 <= len(raw_alphabet) <= _AUTOMATON_MAX_ALPHABET:
        raise CandidateParseError("alphabet must be a nonempty bounded list")
    alphabet: list[str] = []
    for position, symbol in enumerate(raw_alphabet):
        if isinstance(symbol, bool):
            raise CandidateParseError(f"alphabet[{position}] must be a printable character")
        if isinstance(symbol, int) and 0 <= symbol <= 9:
            symbol = str(symbol)
        if (
            not isinstance(symbol, str)
            or len(symbol) != 1
            or ord(symbol) < 32
            or symbol in alphabet
        ):
            raise CandidateParseError(
                f"alphabet[{position}] must be a distinct printable character"
            )
        alphabet.append(symbol)

    raw_table = inputs.get("transition_table")
    if not isinstance(raw_table, list) or len(raw_table) != len(states):
        raise CandidateParseError("transition_table must have one row per state")
    raw_rows: list[list[int]] = []
    for row_index, raw_row in enumerate(raw_table):
        if not isinstance(raw_row, list) or len(raw_row) != len(alphabet):
            raise CandidateParseError(
                f"transition_table[{row_index}] must have one entry per symbol"
            )
        row: list[int] = []
        for column, destination in enumerate(raw_row):
            if isinstance(destination, bool) or not isinstance(destination, int):
                raise CandidateParseError(
                    f"transition_table[{row_index}][{column}] must be an integer"
                )
            row.append(destination)
        raw_rows.append(row)

    raw_start = _safe_label(inputs.get("start"), label="start")
    raw_accepting = inputs.get("accepting")
    if not isinstance(raw_accepting, list) or len(raw_accepting) > len(states):
        raise CandidateParseError("accepting must be a bounded list of states")
    accepting_values = [
        _safe_label(raw_state, label=f"accepting[{position}]")
        for position, raw_state in enumerate(raw_accepting)
    ]

    def is_index(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(states)

    label_table = all(destination in state_index for row in raw_rows for destination in row)
    index_table = all(is_index(destination) for row in raw_rows for destination in row)
    start_is_label = raw_start in state_index
    start_is_index = is_index(raw_start)
    accepting_labels = all(value in state_index for value in accepting_values)

    if label_table and start_is_label and accepting_labels:
        transition_table = [list(row) for row in raw_rows]
        start = raw_start
        accepting = list(accepting_values)
    elif (
        index_table
        and (start_is_label or start_is_index)
        and all(value in state_index or is_index(value) for value in accepting_values)
    ):
        transition_table = [[states[destination] for destination in row] for row in raw_rows]
        start = raw_start if start_is_label else states[raw_start]
        accepting = [value if value in state_index else states[value] for value in accepting_values]
    else:
        raise CandidateParseError(
            "transition table, start, and accepting states use inconsistent labels"
        )
    if len(set(accepting)) != len(accepting):
        raise CandidateParseError("accepting contains a duplicate state")

    input_word = inputs.get("input_word")
    if not isinstance(input_word, str) or len(input_word) > _AUTOMATON_MAX_WORD:
        raise CandidateParseError("input_word must be a bounded string")
    alphabet_set = set(alphabet)
    if any(symbol not in alphabet_set for symbol in input_word):
        raise CandidateParseError("input_word uses a symbol outside the alphabet")
    return states_value, alphabet, transition_table, start, accepting, input_word


def _automaton_derivation(
    states_value: int | list[Any],
    alphabet: Sequence[str],
    transition_table: Sequence[Sequence[Any]],
    start: Any,
    accepting: Sequence[Any],
    input_word: str,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    states = list(range(states_value)) if isinstance(states_value, int) else list(states_value)
    index = {state: position for position, state in enumerate(states)}
    rows = [[index[destination] for destination in row] for row in transition_table]
    accepting_set = {index[state] for state in accepting}
    alphabet_index = {symbol: position for position, symbol in enumerate(alphabet)}

    current = index[start]
    trace = [start]
    for symbol in input_word:
        current = rows[current][alphabet_index[symbol]]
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
    reachable_states = sorted(
        (states[position] for position in reachable_indices),
        key=_label_sort_key,
    )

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
        raise CandidateParseError("partition refinement exceeded its bound")

    partition = [
        sorted(
            (states[position] for position in block),
            key=_label_sort_key,
        )
        for block in blocks
    ]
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


def _parse_heyting_spec(
    spec: Mapping[str, Any],
) -> tuple[list[Any], list[list[Any]], Any, Any, list[list[bool]]]:
    inputs = _require_inputs(spec, "heyting_lattice")
    raw_elements = inputs.get("elements")
    if not isinstance(raw_elements, list) or not 1 <= len(raw_elements) <= _LATTICE_MAX_ELEMENTS:
        raise CandidateParseError("elements must be a nonempty bounded list")
    elements: list[Any] = []
    for position, raw_element in enumerate(raw_elements):
        element = _safe_label(raw_element, label=f"elements[{position}]")
        if element in elements:
            raise CandidateParseError("element labels must be distinct")
        elements.append(element)
    index = {element: position for position, element in enumerate(elements)}
    size = len(elements)

    raw_order = inputs.get("order_pairs")
    if not isinstance(raw_order, list) or len(raw_order) > size * size:
        raise CandidateParseError("order_pairs must be a bounded list of pairs")
    order_set: set[tuple[Any, Any]] = set()
    for position, raw_pair in enumerate(raw_order):
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
            raise CandidateParseError(f"order_pairs[{position}] must be [a,b]")
        left = _safe_label(raw_pair[0], label=f"order_pairs[{position}][0]")
        right = _safe_label(raw_pair[1], label=f"order_pairs[{position}][1]")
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

    le = [[False] * size for _ in range(size)]
    for left, right in order_set:
        le[index[left]][index[right]] = True
    for middle in range(size):
        for left in range(size):
            if not le[left][middle]:
                continue
            for right in range(size):
                if le[middle][right] and not le[left][right]:
                    raise CandidateParseError("order_pairs must be transitive")

    a_label = _safe_label(inputs.get("a"), label="a")
    b_label = _safe_label(inputs.get("b"), label="b")
    if a_label not in index or b_label not in index:
        raise CandidateParseError("a and b must be element labels")
    order_pairs = [
        [left, right]
        for left, right in sorted(
            order_set,
            key=lambda pair: (index[pair[0]], index[pair[1]]),
        )
    ]
    return elements, order_pairs, a_label, b_label, le


def _heyting_derivation(
    elements: Sequence[Any],
    order_pairs: Sequence[Sequence[Any]],
    a_label: Any,
    b_label: Any,
    le: Sequence[Sequence[bool]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    index = {element: position for position, element in enumerate(elements)}
    size = len(elements)
    bottom_candidates = [
        candidate for candidate in range(size) if all(le[candidate][other] for other in range(size))
    ]
    top_candidates = [
        candidate for candidate in range(size) if all(le[other][candidate] for other in range(size))
    ]
    if len(bottom_candidates) != 1 or len(top_candidates) != 1:
        raise CandidateParseError("finite lattice must have unique bottom and top")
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
                    raise CandidateParseError("order does not define a distributive lattice")
    if checked != triple_bound:
        raise CandidateParseError("distributivity check exceeded its bound")

    def relative_pseudocomplement(first: int, second: int) -> int:
        candidates = [candidate for candidate in range(size) if le[meet[candidate][first]][second]]
        maxima = [
            candidate
            for candidate in candidates
            if not any(other != candidate and le[candidate][other] for other in candidates)
        ]
        if len(maxima) != 1:
            raise CandidateParseError("relative pseudocomplement is not a maximum")
        if not all(le[candidate][maxima[0]] for candidate in candidates):
            raise CandidateParseError("relative pseudocomplement candidate is not greatest")
        return maxima[0]

    a_index = index[a_label]
    b_index = index[b_label]
    relative = relative_pseudocomplement(a_index, b_index)
    negation = relative_pseudocomplement(a_index, bottom)
    double_negation = relative_pseudocomplement(negation, bottom)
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


def _parse_mapping(
    raw_mapping: object,
    domain_elements: Sequence[Any],
    codomain_elements: Sequence[Any],
    *,
    label: str,
) -> list[Any]:
    codomain_set = set(codomain_elements)
    if isinstance(raw_mapping, Mapping):
        if len(raw_mapping) != len(domain_elements):
            raise CandidateParseError(f"{label} must assign every domain element once")
        exact_keys = all(element in raw_mapping for element in domain_elements)
        string_keys = all(str(element) in raw_mapping for element in domain_elements)
        if not exact_keys and not string_keys:
            raise CandidateParseError(f"{label} has an invalid domain key")
        use_strings = not exact_keys
        assignments: dict[Any, Any] = {}
        used_keys: set[Any] = set()
        for element in domain_elements:
            key = str(element) if use_strings else element
            if key in used_keys:
                raise CandidateParseError(f"{label} has an ambiguous domain key")
            used_keys.add(key)
            image = _safe_label(raw_mapping[key], label=f"{label}[{element!r}]")
            if image not in codomain_set:
                raise CandidateParseError(f"{label} image is outside the codomain")
            assignments[element] = image
        return [assignments[element] for element in domain_elements]

    if not isinstance(raw_mapping, list):
        raise CandidateParseError(f"{label} must be an image list or a mapping")
    if len(raw_mapping) != len(domain_elements):
        raise CandidateParseError(f"{label} must assign every domain element once")
    if raw_mapping and all(
        isinstance(entry, (list, tuple)) and len(entry) == 2 for entry in raw_mapping
    ):
        assignments = {}
        for entry in raw_mapping:
            source = _safe_label(entry[0], label=f"{label} source")
            target = _safe_label(entry[1], label=f"{label} target")
            if source not in domain_elements:
                raise CandidateParseError(f"{label} has an unknown domain element")
            if source in assignments:
                raise CandidateParseError(f"{label} assigns a domain element twice")
            if target not in codomain_set:
                raise CandidateParseError(f"{label} image is outside the codomain")
            assignments[source] = target
        return [assignments[element] for element in domain_elements]

    images: list[Any] = []
    for position, raw_image in enumerate(raw_mapping):
        image = _safe_label(raw_image, label=f"{label}[{position}]")
        if image not in codomain_set:
            raise CandidateParseError(f"{label}[{position}] is outside the codomain")
        images.append(image)
    return images


def _parse_category_spec(
    spec: Mapping[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[list[str]],
]:
    inputs = _require_inputs(spec, "finite_category")
    raw_objects = inputs.get("objects")
    if not isinstance(raw_objects, list) or not 1 <= len(raw_objects) <= _CATEGORY_MAX_OBJECTS:
        raise CandidateParseError("objects must be a nonempty bounded list")
    objects: list[dict[str, Any]] = []
    object_names: set[str] = set()
    for object_index, raw_object in enumerate(raw_objects):
        if not isinstance(raw_object, Mapping):
            raise CandidateParseError(f"objects[{object_index}] must be an object")
        name = _safe_name(raw_object.get("name"), label=f"objects[{object_index}].name")
        if name in object_names:
            raise CandidateParseError("object names must be distinct")
        raw_elements = raw_object.get("elements")
        if not isinstance(raw_elements, list) or len(raw_elements) > _CATEGORY_MAX_ELEMENTS:
            raise CandidateParseError(f"objects[{object_index}].elements must be a bounded list")
        elements: list[Any] = []
        for element_index, raw_element in enumerate(raw_elements):
            element = _safe_label(
                raw_element,
                label=f"objects[{object_index}].elements[{element_index}]",
            )
            if element in elements:
                raise CandidateParseError("an object cannot contain duplicate elements")
            elements.append(element)
        object_names.add(name)
        objects.append({"name": name, "elements": elements})
    object_by_name = {obj["name"]: obj for obj in objects}

    raw_morphisms = inputs.get("morphisms")
    if not isinstance(raw_morphisms, list) or len(raw_morphisms) > _CATEGORY_MAX_MORPHISMS:
        raise CandidateParseError("morphisms must be a bounded list")
    morphisms: list[dict[str, Any]] = []
    morphism_names: set[str] = set()
    for morphism_index, raw_morphism in enumerate(raw_morphisms):
        if not isinstance(raw_morphism, Mapping):
            raise CandidateParseError(f"morphisms[{morphism_index}] must be an object")
        name = _safe_name(
            raw_morphism.get("name"),
            label=f"morphisms[{morphism_index}].name",
        )
        if name in morphism_names:
            raise CandidateParseError("morphism names must be distinct")
        domain = _safe_name(
            raw_morphism.get("domain"),
            label=f"morphisms[{morphism_index}].domain",
        )
        codomain = _safe_name(
            raw_morphism.get("codomain"),
            label=f"morphisms[{morphism_index}].codomain",
        )
        if domain not in object_by_name or codomain not in object_by_name:
            raise CandidateParseError("morphism references an unknown object")
        mapping = _parse_mapping(
            raw_morphism.get("mapping"),
            object_by_name[domain]["elements"],
            object_by_name[codomain]["elements"],
            label=f"morphisms[{morphism_index}].mapping",
        )
        morphism_names.add(name)
        morphisms.append(
            {
                "name": name,
                "domain": domain,
                "codomain": codomain,
                "mapping": mapping,
            }
        )

    raw_queries = inputs.get("pullback_queries")
    if not isinstance(raw_queries, list) or len(raw_queries) > _CATEGORY_MAX_QUERIES:
        raise CandidateParseError("pullback_queries must be a bounded list")
    pullback_queries: list[list[str]] = []
    for query_index, raw_query in enumerate(raw_queries):
        if isinstance(raw_query, Mapping):
            first = _safe_name(
                raw_query.get("f"),
                label=f"pullback_queries[{query_index}].f",
            )
            second = _safe_name(
                raw_query.get("g"),
                label=f"pullback_queries[{query_index}].g",
            )
        elif isinstance(raw_query, (list, tuple)) and len(raw_query) == 2:
            first = _safe_name(
                raw_query[0],
                label=f"pullback_queries[{query_index}][0]",
            )
            second = _safe_name(
                raw_query[1],
                label=f"pullback_queries[{query_index}][1]",
            )
        else:
            raise CandidateParseError(
                f"pullback_queries[{query_index}] must be a pair of morphisms"
            )
        if first not in morphism_names or second not in morphism_names:
            raise CandidateParseError("pullback query references an unknown morphism")
        pullback_queries.append([first, second])
    raw_composition_queries = inputs.get("composition_queries")
    if not isinstance(raw_composition_queries, list) or not 1 <= len(raw_composition_queries) <= 12:
        raise CandidateParseError("composition_queries must be a bounded nonempty list")
    composition_queries: list[list[str]] = []
    for query_index, raw_query in enumerate(raw_composition_queries):
        if isinstance(raw_query, Mapping):
            first = _safe_name(
                raw_query.get("f"),
                label=f"composition_queries[{query_index}].f",
            )
            second = _safe_name(
                raw_query.get("g"),
                label=f"composition_queries[{query_index}].g",
            )
        elif isinstance(raw_query, (list, tuple)) and len(raw_query) == 2:
            first = _safe_name(
                raw_query[0],
                label=f"composition_queries[{query_index}][0]",
            )
            second = _safe_name(
                raw_query[1],
                label=f"composition_queries[{query_index}][1]",
            )
        else:
            raise CandidateParseError(
                f"composition_queries[{query_index}] must be a pair of morphisms"
            )
        if first not in morphism_names or second not in morphism_names:
            raise CandidateParseError("composition query references an unknown morphism")
        composition_queries.append([first, second])
    morphism_by_name = {morphism["name"]: morphism for morphism in morphisms}
    for first, second in pullback_queries:
        if morphism_by_name[first]["codomain"] != morphism_by_name[second]["codomain"]:
            raise CandidateParseError("pullback query morphisms must have a common codomain")
    for first, second in composition_queries:
        if morphism_by_name[first]["codomain"] != morphism_by_name[second]["domain"]:
            raise CandidateParseError("composition query morphisms must be composable")
    return objects, morphisms, pullback_queries, composition_queries


def _category_compose(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    object_by_name: Mapping[str, Mapping[str, Any]],
) -> list[Any]:
    second_domain = object_by_name[second["domain"]]["elements"]
    second_images = dict(zip(second_domain, second["mapping"], strict=True))
    return [second_images[image] for image in first["mapping"]]


def _validate_category(
    objects: Sequence[Mapping[str, Any]],
    morphisms: Sequence[Mapping[str, Any]],
) -> None:
    object_by_name = {obj["name"]: obj for obj in objects}
    signatures: set[tuple[str, str, tuple[Any, ...]]] = set()
    for morphism in morphisms:
        signature = (
            morphism["domain"],
            morphism["codomain"],
            tuple(morphism["mapping"]),
        )
        if signature in signatures:
            raise CandidateParseError("category contains a duplicate function")
        signatures.add(signature)
    for obj in objects:
        identity_signature = (
            obj["name"],
            obj["name"],
            tuple(obj["elements"]),
        )
        if identity_signature not in signatures:
            raise CandidateParseError("category is missing an identity morphism")
    composition_bound = _exact_integer(
        Fraction(_CATEGORY_MAX_COMPOSITIONS),
        label="composition bound",
    )
    compositions = 0
    for first in morphisms:
        for second in morphisms:
            if first["codomain"] != second["domain"]:
                continue
            compositions += 1
            if compositions > composition_bound:
                raise CandidateParseError("category has too many compositions")
            composite = _category_compose(first, second, object_by_name)
            signature = (
                first["domain"],
                second["codomain"],
                tuple(composite),
            )
            if signature not in signatures:
                raise CandidateParseError("category is not closed under composition")


def _category_derivation(
    objects: Sequence[Mapping[str, Any]],
    morphisms: Sequence[Mapping[str, Any]],
    pullback_queries: Sequence[Sequence[str]],
    composition_queries: Sequence[Sequence[str]],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    _validate_category(objects, morphisms)
    object_by_name = {obj["name"]: obj for obj in objects}
    morphism_by_name = {morphism["name"]: morphism for morphism in morphisms}

    compositions: list[dict[str, Any]] = []
    composition_lookup: dict[tuple[str, str], list[Any]] = {}
    for first in morphisms:
        for second in morphisms:
            if first["codomain"] != second["domain"]:
                continue
            composition_lookup[(first["name"], second["name"])] = _category_compose(
                first,
                second,
                object_by_name,
            )
    for first_name, second_name in composition_queries:
        compositions.append(
            {
                "f": first_name,
                "g": second_name,
                "composite": composition_lookup[(first_name, second_name)],
            }
        )

    morphism_classes: list[dict[str, Any]] = []
    for target in morphisms:
        domain_elements = object_by_name[target["domain"]]["elements"]
        codomain_elements = object_by_name[target["codomain"]]["elements"]
        monic = len(set(target["mapping"])) == len(domain_elements)
        epic = set(target["mapping"]) == set(codomain_elements)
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
        first_domain = object_by_name[first["domain"]]["elements"]
        second_domain = object_by_name[second["domain"]]["elements"]
        first_images = dict(zip(first_domain, first["mapping"], strict=True))
        second_images = dict(zip(second_domain, second["mapping"], strict=True))
        pairs = [
            [left, right]
            for left in first_domain
            for right in second_domain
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


@register_verifier
class FiniteAutomatonVerifier(L3SpecVerifierBase):
    verifier_id = "msc03_automata_language_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        states, alphabet, table, start, accepting, word = _parse_automaton_spec(spec)
        return _automaton_derivation(states, alphabet, table, start, accepting, word)


@register_verifier
class HeytingLatticeVerifier(L3SpecVerifierBase):
    verifier_id = "msc06_heyting_lattice_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        elements, order_pairs, a_label, b_label, le = _parse_heyting_spec(spec)
        return _heyting_derivation(elements, order_pairs, a_label, b_label, le)


@register_verifier
class FiniteCategoryVerifier(L3SpecVerifierBase):
    verifier_id = "msc18_finite_category_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        objects, morphisms, queries, composition_queries = _parse_category_spec(spec)
        return _category_derivation(objects, morphisms, queries, composition_queries)
