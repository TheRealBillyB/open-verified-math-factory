"""Exact, near-duplicate, structural, and split-isolation controls."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field

import sympy as sp

_SPECIAL_CONSTANTS = {sp.Integer(-2), sp.Integer(-1), sp.Integer(0), sp.Integer(1), sp.Integer(2)}
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

DATASET_SPLIT_POLICY_VERSION = "v1"
DATASET_SPLIT_SEED = 0
DATASET_TEST_FRACTION = 0.05


def normalize_problem_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def exact_problem_hash(text: str) -> str:
    return hashlib.sha256(normalize_problem_text(text).encode("utf-8")).hexdigest()


def make_structure_hash(generator_id: str, structure_key: str) -> str:
    payload = f"{generator_id}\0{structure_key}".encode()
    return hashlib.sha256(payload).hexdigest()


def _is_order_insensitive(node: sp.Basic) -> bool:
    return isinstance(node, (sp.Add, sp.Mul)) and node.is_commutative is True


def _shape_key(node: sp.Basic) -> tuple[object, ...]:
    """Return a coefficient-independent structural ordering key."""

    if isinstance(node, sp.MatrixBase):
        return ("matrix", tuple(_shape_key(value) for value in node))
    if isinstance(node, sp.Pow):
        exponent_key = (
            ("number", sp.srepr(node.exp)) if node.exp.is_Number else _shape_key(node.exp)
        )
        return ("pow", _shape_key(node.base), exponent_key)
    if isinstance(node, sp.Number):
        value = sp.srepr(node) if node in _SPECIAL_CONSTANTS else "*"
        return ("number", value)
    if node.is_Atom:
        return ("atom", sp.srepr(node))
    arguments = [_shape_key(argument) for argument in node.args]
    if _is_order_insensitive(node):
        arguments.sort(key=repr)
    return (node.func.__name__, tuple(arguments))


def _ordered_arguments(node: sp.Basic) -> list[sp.Basic]:
    if _is_order_insensitive(node):
        return sorted(node.args, key=_shape_key)
    return list(node.args)


def _assign_constant_placeholders(
    node: sp.Basic,
    mapping: dict[sp.Number, sp.Symbol],
) -> dict[sp.Number, sp.Symbol]:
    if isinstance(node, sp.MatrixBase):
        for value in node:
            _assign_constant_placeholders(value, mapping)
        return mapping
    if isinstance(node, sp.Pow):
        _assign_constant_placeholders(node.base, mapping)
        if not node.exp.is_Number:
            _assign_constant_placeholders(node.exp, mapping)
        return mapping
    if isinstance(node, sp.Number):
        if node not in _SPECIAL_CONSTANTS and node not in mapping:
            mapping[node] = sp.Symbol(f"c{len(mapping)}")
        return mapping
    if node.is_Atom:
        return mapping
    for argument in _ordered_arguments(node):
        _assign_constant_placeholders(argument, mapping)
    return mapping


def _replace_abstractable_constants(
    node: sp.Basic,
    constant_map: dict[sp.Number, sp.Symbol],
) -> sp.Basic:
    if isinstance(node, sp.MatrixBase):
        return node.applyfunc(lambda value: _replace_abstractable_constants(value, constant_map))
    if isinstance(node, sp.Pow):
        base = _replace_abstractable_constants(node.base, constant_map)
        exponent = (
            node.exp
            if node.exp.is_Number
            else _replace_abstractable_constants(node.exp, constant_map)
        )
        return sp.Pow(base, exponent, evaluate=False)
    if isinstance(node, sp.Number):
        return constant_map.get(node, node)
    if node.is_Atom:
        return node
    arguments = [_replace_abstractable_constants(argument, constant_map) for argument in node.args]
    if _is_order_insensitive(node):
        arguments = sorted(arguments, key=_shape_key)
    return node.func(*arguments)


def canonical_sympy_structure(expression: sp.Basic) -> str:
    """Alpha-rename symbols and abstract coefficients, not exponent values."""

    expression = sp.sympify(expression)
    symbols = sorted(expression.free_symbols, key=lambda symbol: symbol.name)
    symbol_map = {
        symbol: sp.Symbol(f"v{index}", commutative=symbol.is_commutative)
        for index, symbol in enumerate(symbols)
    }
    expression = expression.xreplace(symbol_map)

    constant_map = _assign_constant_placeholders(expression, {})
    expression = _replace_abstractable_constants(expression, constant_map)

    with suppress(Exception):
        expression = sp.expand(expression)
    return sp.srepr(expression)


def _stable_hash(value: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(),
        "big",
    )


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize_problem_text(text))


def simhash64(text: str, *, shingle_size: int = 3) -> int:
    tokens = _tokens(text)
    if not tokens:
        return 0
    shingles = (
        tokens
        if len(tokens) < shingle_size
        else [
            " ".join(tokens[index : index + shingle_size])
            for index in range(len(tokens) - shingle_size + 1)
        ]
    )
    weights = [0] * 64
    for shingle in shingles:
        feature = _stable_hash(shingle)
        for bit in range(64):
            weights[bit] += 1 if feature & (1 << bit) else -1
    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return result


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


@dataclass(frozen=True, slots=True)
class SplitAssigner:
    test_fraction: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.test_fraction <= 1.0:
            raise ValueError("test_fraction must be between 0 and 1")

    def split_for(self, structure_hash: str) -> str:
        payload = f"{self.seed}\0{structure_hash}".encode()
        value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
        bucket = value / float(1 << 64)
        return "test" if bucket < self.test_fraction else "train"


@dataclass(slots=True)
class StructureEntry:
    split: str
    framings: set[str] = field(default_factory=set)
    count: int = 0
    fingerprints: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class DedupDecision:
    accepted: bool
    reason: str
    split: str | None = None
    structure_hash: str | None = None


class DedupGate:
    """In-process deterministic gate used by the export sink."""

    def __init__(
        self,
        *,
        framing_cap: int = 5,
        near_duplicate_distance: int = 3,
        split_assigner: SplitAssigner | None = None,
        distinct_framings_only: bool = True,
    ) -> None:
        if framing_cap < 1:
            raise ValueError("framing_cap must be positive")
        self.framing_cap = framing_cap
        self.distinct_framings_only = distinct_framings_only
        self.split_assigner = split_assigner or SplitAssigner()
        self._exact_hashes: set[str] = set()
        self._verified_structures: set[str] = set()
        self._near_distance = near_duplicate_distance
        self.structures: dict[str, StructureEntry] = {}

    def check_and_add(
        self,
        *,
        problem_text: str,
        structure_hash: str,
        framing_type: str,
    ) -> DedupDecision:
        exact_hash = exact_problem_hash(problem_text)
        if exact_hash in self._exact_hashes:
            return DedupDecision(False, "exact_duplicate", structure_hash=structure_hash)

        entry = self.structures.get(structure_hash)
        split = entry.split if entry is not None else self.split_assigner.split_for(structure_hash)
        if entry is not None:
            if entry.count >= self.framing_cap:
                return DedupDecision(
                    False,
                    "framing_cap_reached",
                    split=split,
                    structure_hash=structure_hash,
                )
            if self.distinct_framings_only and framing_type in entry.framings:
                return DedupDecision(
                    False,
                    "framing_type_already_used",
                    split=split,
                    structure_hash=structure_hash,
                )

        fingerprint = simhash64(problem_text)
        if entry is not None and any(
            hamming_distance(fingerprint, existing) <= self._near_distance
            for existing in entry.fingerprints
        ):
            return DedupDecision(
                False,
                "near_duplicate",
                split=split,
                structure_hash=structure_hash,
            )

        if entry is None:
            entry = StructureEntry(split=split)
            self.structures[structure_hash] = entry
        entry.count += 1
        entry.framings.add(framing_type)
        entry.fingerprints.append(fingerprint)
        self._exact_hashes.add(exact_hash)
        return DedupDecision(True, "accepted", split=split, structure_hash=structure_hash)

    def assert_split_isolation(self) -> None:
        train = {key for key, entry in self.structures.items() if entry.split == "train"}
        test = {key for key, entry in self.structures.items() if entry.split == "test"}
        if not train.isdisjoint(test):
            raise AssertionError("structure_hash leakage between train and test")

    def begin_batch(self) -> None:
        return None

    def commit_batch(self, **kwargs: object) -> None:
        return None

    def rollback_batch(self) -> None:
        return None

    def structure_count(self) -> int:
        return len(self.structures)

    def mark_verified_structure(self, structure_hash: str) -> bool:
        if structure_hash in self._verified_structures:
            return False
        self._verified_structures.add(structure_hash)
        return True

    def close(self) -> None:
        return None

    def export_state(self) -> dict[str, object]:
        """Return a JSON-serializable snapshot for local audit metadata."""

        return {
            "framing_cap": self.framing_cap,
            "structure_count": len(self.structures),
            "structures": {
                key: {
                    "split": entry.split,
                    "framings": sorted(entry.framings),
                    "count": entry.count,
                }
                for key, entry in sorted(self.structures.items())
            },
        }

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.export_state(), handle, indent=2, sort_keys=True)
            handle.write("\n")


def assert_split_isolation(rows: Iterable[dict[str, object]]) -> None:
    train = {str(row["structure_hash"]) for row in rows if row.get("split") == "train"}
    test = {str(row["structure_hash"]) for row in rows if row.get("split") == "test"}
    if not train.isdisjoint(test):
        raise AssertionError("structure_hash leakage between train and test")
