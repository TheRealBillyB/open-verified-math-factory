from __future__ import annotations

import json
from typing import Any

from .wave2_common import L2SpecGenerator


def json_answer(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def step_text(operation: str, **values: Any) -> str:
    return json_answer({"step": operation, **values})


class L3SpecGenerator(L2SpecGenerator):
    """Shared deterministic generator for Batch 4 L3-first families."""
