from __future__ import annotations

import math
import random
from typing import Any

from ..registry import register_generator
from .batch4_common import L3SpecGenerator, json_answer, step_text

_MODES = ("cyclic", "dihedral", "direct_product")
_ANSWER_FIELDS = [
    "mode",
    "group_order",
    "center_size",
    "conjugacy_class_count",
    "subgroup_count",
    "element_order_histogram",
    "marked_index",
    "marked_order",
    "marked_class_size",
]

_OUTPUT_CONVENTION = (
    "Return a JSON object with exactly the keys mode, group_order, center_size, "
    "conjugacy_class_count, subgroup_count, element_order_histogram, "
    "marked_index, marked_order, and marked_class_size. The mode value must be "
    "the stated mode string. group_order is the number of group elements; "
    "center_size is the number of elements commuting with every element; "
    "conjugacy_class_count is the number of conjugacy classes; and "
    "subgroup_count is the number of subgroups. element_order_histogram must "
    "be a list of [order,count] integer pairs sorted by strictly increasing "
    "order, with one pair for each element order that occurs and counts "
    "summing to group_order. marked_index is the supplied element index, "
    "marked_order is that element's order, and marked_class_size is the "
    "cardinality of its conjugacy class."
)


def _mode_for_difficulty(difficulty: int) -> str:
    return _MODES[difficulty % len(_MODES)]


def _factorize(value: int) -> dict[int, int]:
    factors: dict[int, int] = {}
    divisor = 2
    remaining = value
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors[divisor] = factors.get(divisor, 0) + 1
            remaining //= divisor
        divisor += 1
    if remaining > 1:
        factors[remaining] = factors.get(remaining, 0) + 1
    return factors


def _divisors(value: int) -> list[int]:
    divisors = [1]
    for prime, exponent in _factorize(value).items():
        divisors = [base * prime**power for base in divisors for power in range(exponent + 1)]
    return sorted(divisors)


def _totient(value: int) -> int:
    result = value
    for prime in _factorize(value):
        result = result // prime * (prime - 1)
    return result


def _histogram(counts: dict[int, int]) -> list[list[int]]:
    return [[order, counts[order]] for order in sorted(counts)]


def _make_spec(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "task_type": "finite_group_invariants",
        "inputs": inputs,
        "answer_schema": {
            "kind": "json_object",
            "fields": list(_ANSWER_FIELDS),
        },
    }


def _package(
    inputs: dict[str, Any],
    *,
    group_order: int,
    center_size: int,
    conjugacy_class_count: int,
    subgroup_count: int,
    element_order_histogram: list[list[int]],
    marked_index: int,
    marked_order: int,
    marked_class_size: int,
    structure_key: str,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    answer = {
        "mode": inputs["mode"],
        "group_order": group_order,
        "center_size": center_size,
        "conjugacy_class_count": conjugacy_class_count,
        "subgroup_count": subgroup_count,
        "element_order_histogram": element_order_histogram,
        "marked_index": marked_index,
        "marked_order": marked_order,
        "marked_class_size": marked_class_size,
    }
    group_parameters = {key: value for key, value in inputs.items() if key != "marked_index"}
    steps = (
        step_text("group_parameters", **group_parameters),
        step_text("element_order_histogram", value=element_order_histogram),
        step_text(
            "center_and_classes",
            center_size=center_size,
            conjugacy_class_count=conjugacy_class_count,
        ),
        step_text("subgroup_count", value=subgroup_count),
        step_text(
            "marked_element",
            marked_index=marked_index,
            marked_order=marked_order,
            marked_class_size=marked_class_size,
        ),
    )
    return _make_spec(inputs), json_answer(answer), steps, structure_key


def _cyclic_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    upper = 1000 + 1000 * difficulty
    n = rng.randint(2, upper)
    marked_index = rng.randrange(n)
    divisors = _divisors(n)
    histogram = [[divisor, _totient(divisor)] for divisor in divisors]
    subgroup_count = len(divisors)
    marked_order = n // math.gcd(n, marked_index)
    inputs = {"mode": "cyclic", "n": n, "marked_index": marked_index}
    return _package(
        inputs,
        group_order=n,
        center_size=n,
        conjugacy_class_count=n,
        subgroup_count=subgroup_count,
        element_order_histogram=histogram,
        marked_index=marked_index,
        marked_order=marked_order,
        marked_class_size=1,
        structure_key=f"finite_group_invariants:cyclic:n={n}:marked={marked_index}",
    )


def _dihedral_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    upper = 500 + 500 * difficulty
    n = rng.randint(3, upper)
    marked_index = rng.randrange(2 * n)
    divisors = _divisors(n)
    rotation_counts = {divisor: _totient(divisor) for divisor in divisors}
    rotation_counts[2] = rotation_counts.get(2, 0) + n
    histogram = _histogram(rotation_counts)
    subgroup_count = len(divisors) + sum(divisors)
    if marked_index < n:
        marked_order = n // math.gcd(n, marked_index)
        marked_class_size = 1 if marked_index == 0 or (n % 2 == 0 and marked_index == n // 2) else 2
    else:
        marked_order = 2
        marked_class_size = n if n % 2 else n // 2
    inputs = {"mode": "dihedral", "n": n, "marked_index": marked_index}
    return _package(
        inputs,
        group_order=2 * n,
        center_size=1 if n % 2 else 2,
        conjugacy_class_count=(n + 3) // 2 if n % 2 else (n + 6) // 2,
        subgroup_count=subgroup_count,
        element_order_histogram=histogram,
        marked_index=marked_index,
        marked_order=marked_order,
        marked_class_size=marked_class_size,
        structure_key=(f"finite_group_invariants:dihedral:n={n}:marked={marked_index}"),
    )


def _direct_product_spec(
    rng: random.Random,
    difficulty: int,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    upper = 8 + difficulty
    m = rng.randint(2, upper)
    n = rng.randint(2, upper)
    marked_index = rng.randrange(m * n)
    marked_a, marked_b = divmod(marked_index, n)

    order_counts: dict[int, int] = {}
    for a in range(m):
        order_a = m // math.gcd(m, a)
        for b in range(n):
            order_b = n // math.gcd(n, b)
            order = math.lcm(order_a, order_b)
            order_counts[order] = order_counts.get(order, 0) + 1
    histogram = _histogram(order_counts)

    m_divisors = _divisors(m)
    n_divisors = _divisors(n)
    subgroup_count = sum(math.gcd(d, e) for d in m_divisors for e in n_divisors)
    marked_order = math.lcm(
        m // math.gcd(m, marked_a),
        n // math.gcd(n, marked_b),
    )
    inputs = {
        "mode": "direct_product",
        "m": m,
        "n": n,
        "marked_index": marked_index,
    }
    return _package(
        inputs,
        group_order=m * n,
        center_size=m * n,
        conjugacy_class_count=m * n,
        subgroup_count=subgroup_count,
        element_order_histogram=histogram,
        marked_index=marked_index,
        marked_order=marked_order,
        marked_class_size=1,
        structure_key=(f"finite_group_invariants:direct_product:m={m}:n={n}:marked={marked_index}"),
    )


def _build_for_mode(
    rng: random.Random,
    difficulty: int,
    mode: str,
) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
    if mode == "cyclic":
        return _cyclic_spec(rng, difficulty)
    if mode == "dihedral":
        return _dihedral_spec(rng, difficulty)
    if mode == "direct_product":
        return _direct_product_spec(rng, difficulty)
    raise ValueError(f"unknown finite-group mode: {mode}")


def _symbolic_description(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    mode = values["mode"]
    if mode == "cyclic":
        n = values["n"]
        return (
            f"Let C_n be the additive cyclic group with n = {n}. Its elements "
            f"are 0,1,...,{n - 1}, addition is modulo {n}, and the marked "
            f"element index is k = {values['marked_index']}."
        )
    if mode == "dihedral":
        n = values["n"]
        return (
            f"Let D_n = <r,s | r^n = s^2 = 1, srs = r^(-1)> with n = {n}, "
            f"so D_n has order {2 * n}. Index the rotation r^k by k for "
            f"0 <= k < {n}, and index the reflection r^j s by {n} + j for "
            f"0 <= j < {n}. The marked element index is "
            f"k = {values['marked_index']}."
        )
    m = values["m"]
    n = values["n"]
    return (
        f"Let C_m x C_n be the additive direct product with m = {m} and "
        f"n = {n}. Its elements are pairs (a,b) with 0 <= a < {m} and "
        f"0 <= b < {n}, added componentwise. The marked flat index "
        f"k = {values['marked_index']} denotes the pair "
        f"(a,b) = (k//{n}, k%{n})."
    )


def _word_description(spec: dict[str, Any]) -> str:
    values = spec["inputs"]
    mode = values["mode"]
    if mode == "cyclic":
        n = values["n"]
        return (
            f"A cyclic counter has {n} states labelled 0 through {n - 1}; "
            f"advancing adds 1 modulo {n}. The marked state has index "
            f"k = {values['marked_index']}. Analyze the additive cyclic "
            "group formed by these states."
        )
    if mode == "dihedral":
        n = values["n"]
        return (
            f"A regular {n}-gon has rotation and reflection symmetries. "
            f"Write its full symmetry group as D_n = <r,s | r^n = s^2 = 1, "
            f"srs = r^(-1)>, of order {2 * n}. Rotations r^k have indices "
            f"0 through {n - 1}, and reflections r^j s have indices {n} "
            f"through {2 * n - 1}. The marked symmetry has index "
            f"k = {values['marked_index']}."
        )
    m = values["m"]
    n = values["n"]
    return (
        f"A two-component system combines independent cyclic counters of "
        f"sizes {m} and {n}. Its states form the additive group "
        f"C_{m} x C_{n}, with pairs (a,b) added componentwise. The marked "
        f"flat index k = {values['marked_index']} identifies "
        f"(a,b) = (k//{n}, k%{n})."
    )


@register_generator
class FiniteGroupInvariantsGenerator(L3SpecGenerator):
    generator_id = "msc20_finite_group_invariants_v1"
    verifier_id = "msc20_finite_group_invariants_verifier_v1"
    msc_codes = ("20D05",)
    msc_primary = "20"
    branch_name = "finite_group_invariants"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc20_finite_group_invariants_family"
    seed_scope = "msc20_finite_group_invariants_family"
    answer_format = "json"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        return _build_for_mode(rng, difficulty, _mode_for_difficulty(difficulty))

    def _render(self, spec: dict[str, Any]) -> str:
        mode = spec["inputs"]["mode"]
        return f'{_symbolic_description(spec)} Use mode="{mode}". {_OUTPUT_CONVENTION}'


@register_generator
class FiniteGroupInvariantsWordProblemGenerator(FiniteGroupInvariantsGenerator):
    generator_id = "msc20_finite_group_invariants_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        mode = spec["inputs"]["mode"]
        return f'{_word_description(spec)} Use mode="{mode}". {_OUTPUT_CONVENTION}'
