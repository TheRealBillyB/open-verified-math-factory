from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError
from .batch4_common import L3SpecVerifierBase, step_text

_MAX_CYCLIC_ORDER = 20_000
_MAX_PRODUCT_FACTOR = 50
_DIRECT_ENUM_MAX_ORDER = 16
_DIRECT_SUBGROUP_MAX_ORDER = 16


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


def _bounded_int(value: object, *, minimum: int, maximum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise CandidateParseError(f"{label} must be an integer in [{minimum},{maximum}]")
    return value


def _multiply(mode: str, m: int, n: int, left: int, right: int) -> int:
    if mode == "cyclic":
        return (left + right) % n
    if mode == "dihedral":
        if left < n and right < n:
            return (left + right) % n
        if left < n <= right:
            return n + (left + right - n) % n
        if right < n <= left:
            return n + (left - n - right) % n
        return (left - right) % n
    left_a, left_b = divmod(left, n)
    right_a, right_b = divmod(right, n)
    return ((left_a + right_a) % m) * n + (left_b + right_b) % n


def _group_order(mode: str, m: int, n: int) -> int:
    if mode == "cyclic":
        return n
    if mode == "dihedral":
        return 2 * n
    return m * n


def _direct_enumeration(mode: str, m: int, n: int) -> dict[str, Any]:
    """Compute group invariants from the operation on a small group."""

    size = _group_order(mode, m, n)
    identity = 0
    inverses: list[int] = []
    for value in range(size):
        inverse = next(
            (
                candidate
                for candidate in range(size)
                if _multiply(mode, m, n, value, candidate) == identity
                and _multiply(mode, m, n, candidate, value) == identity
            ),
            None,
        )
        if inverse is None:
            raise CandidateParseError("failed to find a group inverse")
        inverses.append(inverse)

    element_orders: list[int] = []
    for value in range(size):
        current = identity
        for order in range(1, size + 1):
            current = _multiply(mode, m, n, current, value)
            if current == identity:
                element_orders.append(order)
                break
        else:
            raise CandidateParseError("failed to determine an element order")

    center_size = 0
    for value in range(size):
        if all(
            _multiply(mode, m, n, value, other) == _multiply(mode, m, n, other, value)
            for other in range(size)
        ):
            center_size += 1

    classes: list[set[int]] = []
    seen: set[int] = set()
    class_sizes = [0] * size
    for value in range(size):
        if value in seen:
            continue
        conjugacy_class = {
            _multiply(
                mode,
                m,
                n,
                _multiply(mode, m, n, generator, value),
                inverses[generator],
            )
            for generator in range(size)
        }
        classes.append(conjugacy_class)
        seen.update(conjugacy_class)
        for member in conjugacy_class:
            class_sizes[member] = len(conjugacy_class)

    order_counts: dict[int, int] = {}
    for order in element_orders:
        order_counts[order] = order_counts.get(order, 0) + 1

    return {
        "group_order": size,
        "center_size": center_size,
        "conjugacy_class_count": len(classes),
        "element_order_histogram": _histogram(order_counts),
        "marked_order_by_index": element_orders,
        "marked_class_size_by_index": class_sizes,
    }


def _brute_force_subgroup_count(mode: str, m: int, n: int) -> int:
    """Count closed subsets containing the identity for a small group."""

    size = _group_order(mode, m, n)
    count = 0
    for mask in range(1 << size):
        if not mask & 1:
            continue
        elements = [value for value in range(size) if mask & (1 << value)]
        element_set = set(elements)
        closed = True
        for left in elements:
            for right in elements:
                if _multiply(mode, m, n, left, right) not in element_set:
                    closed = False
                    break
            if not closed:
                break
        if closed:
            count += 1
    return count


def _parse_inputs(
    spec: Mapping[str, Any],
) -> tuple[str, int, int, int]:
    if not isinstance(spec, Mapping):
        raise CandidateParseError("problem_spec must be an object")
    spec_version = spec.get("spec_version")
    if isinstance(spec_version, bool) or spec_version != 1:
        raise CandidateParseError("unsupported problem_spec version")
    if spec.get("task_type") != "finite_group_invariants":
        raise CandidateParseError("unexpected task_type for finite-group verifier")
    inputs = spec.get("inputs")
    if not isinstance(inputs, Mapping):
        raise CandidateParseError("problem_spec inputs must be an object")

    mode = inputs.get("mode")
    marked_index = _bounded_int(
        inputs.get("marked_index"),
        minimum=0,
        maximum=_MAX_CYCLIC_ORDER * _MAX_PRODUCT_FACTOR,
        label="marked_index",
    )
    if mode == "cyclic":
        n = _bounded_int(
            inputs.get("n"),
            minimum=2,
            maximum=_MAX_CYCLIC_ORDER,
            label="n",
        )
        if marked_index >= n:
            raise CandidateParseError("marked_index is outside C_n")
        return mode, 0, n, marked_index
    if mode == "dihedral":
        n = _bounded_int(
            inputs.get("n"),
            minimum=3,
            maximum=_MAX_CYCLIC_ORDER,
            label="n",
        )
        if marked_index >= 2 * n:
            raise CandidateParseError("marked_index is outside D_n")
        return mode, 0, n, marked_index
    if mode == "direct_product":
        m = _bounded_int(
            inputs.get("m"),
            minimum=2,
            maximum=_MAX_PRODUCT_FACTOR,
            label="m",
        )
        n = _bounded_int(
            inputs.get("n"),
            minimum=2,
            maximum=_MAX_PRODUCT_FACTOR,
            label="n",
        )
        if marked_index >= m * n:
            raise CandidateParseError("marked_index is outside C_m x C_n")
        return mode, m, n, marked_index
    raise CandidateParseError("unsupported finite-group mode")


@register_verifier
class FiniteGroupInvariantsVerifier(L3SpecVerifierBase):
    verifier_id = "msc20_finite_group_invariants_verifier_v1"

    def derive_solution(
        self,
        spec: Mapping[str, Any],
    ) -> tuple[object, tuple[str, ...]]:
        mode, m, n, marked_index = _parse_inputs(spec)

        if mode == "cyclic":
            divisors = _divisors(n)
            group_order = n
            center_size = n
            conjugacy_class_count = n
            subgroup_count = len(divisors)
            histogram = [[divisor, _totient(divisor)] for divisor in divisors]
            marked_order = n // math.gcd(n, marked_index)
            marked_class_size = 1
        elif mode == "dihedral":
            divisors = _divisors(n)
            order_counts = {divisor: _totient(divisor) for divisor in divisors}
            order_counts[2] = order_counts.get(2, 0) + n
            group_order = 2 * n
            center_size = 1 if n % 2 else 2
            conjugacy_class_count = (n + 3) // 2 if n % 2 else (n + 6) // 2
            subgroup_count = len(divisors) + sum(divisors)
            histogram = _histogram(order_counts)
            if marked_index < n:
                marked_order = n // math.gcd(n, marked_index)
                marked_class_size = (
                    1 if marked_index == 0 or (n % 2 == 0 and marked_index == n // 2) else 2
                )
            else:
                marked_order = 2
                marked_class_size = n if n % 2 else n // 2
        else:
            order_counts: dict[int, int] = {}
            for a in range(m):
                order_a = m // math.gcd(m, a)
                for b in range(n):
                    order_b = n // math.gcd(n, b)
                    order = math.lcm(order_a, order_b)
                    order_counts[order] = order_counts.get(order, 0) + 1
            group_order = m * n
            center_size = m * n
            conjugacy_class_count = m * n
            subgroup_count = sum(math.gcd(d, e) for d in _divisors(m) for e in _divisors(n))
            histogram = _histogram(order_counts)
            marked_a, marked_b = divmod(marked_index, n)
            marked_order = math.lcm(
                m // math.gcd(m, marked_a),
                n // math.gcd(n, marked_b),
            )
            marked_class_size = 1

        answer = {
            "mode": mode,
            "group_order": group_order,
            "center_size": center_size,
            "conjugacy_class_count": conjugacy_class_count,
            "subgroup_count": subgroup_count,
            "element_order_histogram": histogram,
            "marked_index": marked_index,
            "marked_order": marked_order,
            "marked_class_size": marked_class_size,
        }

        # Independent operation-based checks are deliberately limited to small
        # groups. Large instances use the closed formulas above, avoiding any
        # enumeration proportional to the group order.
        if group_order <= _DIRECT_ENUM_MAX_ORDER:
            direct = _direct_enumeration(mode, m, n)
            for key in (
                "group_order",
                "center_size",
                "conjugacy_class_count",
                "element_order_histogram",
            ):
                if answer[key] != direct[key]:
                    raise CandidateParseError(f"direct enumeration disagrees with {key} formula")
            if marked_order != direct["marked_order_by_index"][marked_index]:
                raise CandidateParseError("direct enumeration disagrees with marked_order")
            if marked_class_size != direct["marked_class_size_by_index"][marked_index]:
                raise CandidateParseError("direct enumeration disagrees with marked_class_size")
            if group_order <= _DIRECT_SUBGROUP_MAX_ORDER:
                enumerated_subgroups = _brute_force_subgroup_count(mode, m, n)
                if subgroup_count != enumerated_subgroups:
                    raise CandidateParseError("direct enumeration disagrees with subgroup_count")

        if sum(
            (Fraction(count) for _, count in histogram),
            Fraction(0),
        ) != Fraction(group_order):
            raise CandidateParseError("element-order histogram has the wrong total")
        if any(
            histogram[index][0] >= histogram[index + 1][0] for index in range(len(histogram) - 1)
        ):
            raise CandidateParseError("element-order histogram is not sorted")

        if mode == "direct_product":
            parameter_step = step_text(
                "group_parameters",
                mode=mode,
                m=m,
                n=n,
            )
        else:
            parameter_step = step_text("group_parameters", mode=mode, n=n)
        steps = (
            parameter_step,
            step_text("element_order_histogram", value=histogram),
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
        return answer, steps
