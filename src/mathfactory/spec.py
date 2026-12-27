"""Canonical JSON encoding and hashing for machine-readable problem specs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def _validate_json_value(value: Any, *, path: str = "spec") -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        raise ValueError(f"{path}: floating-point values are not allowed in exact specs")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path}: object keys must be strings")
            _validate_json_value(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, path=f"{path}[{index}]")
        return
    raise ValueError(f"{path}: unsupported value type {type(value).__name__}")


def canonical_spec_json(spec: Mapping[str, Any]) -> str:
    """Return the canonical JSON representation of a problem specification."""

    if not isinstance(spec, Mapping):
        raise ValueError("problem_spec must be a mapping")
    _validate_json_value(spec)
    return json.dumps(
        spec,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def spec_fingerprint(spec: Mapping[str, Any]) -> str:
    """Return the SHA-256 identity of a canonical problem specification."""

    return hashlib.sha256(canonical_spec_json(spec).encode()).hexdigest()


def parse_spec_json(value: str) -> dict[str, Any]:
    """Parse and validate a canonical problem specification string."""

    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("problem_spec must be a JSON object")
    _validate_json_value(parsed)
    return parsed
