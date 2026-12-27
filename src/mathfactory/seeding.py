"""Deterministic seed, identifier, and serialization helpers."""

from __future__ import annotations

import hashlib
import json
import random
import uuid
from typing import Any

_SEED_MASK = (1 << 63) - 1


def derive_seed(master_seed: int, generator_id: str, index: int) -> int:
    """Derive a stable, worker-independent seed for one generation task."""

    payload = f"mathfactory\0{master_seed}\0{generator_id}\0{index}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & _SEED_MASK


def rng_for(seed: int) -> random.Random:
    return random.Random(seed)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def deterministic_problem_id(
    *,
    generator_id: str,
    seed: int,
    problem: str,
    final_answer: str,
) -> str:
    """Build a UUIDv5 that is stable across processes and Python versions."""

    identity = canonical_json(
        {
            "generator_id": generator_id,
            "seed": seed,
            "problem": problem,
            "final_answer": final_answer,
        }
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mathfactory:{identity}"))
