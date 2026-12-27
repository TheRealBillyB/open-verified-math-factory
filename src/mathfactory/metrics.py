"""Generation-quality metrics and diminishing-returns detection."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RunStats:
    attempted: int = 0
    verified: int = 0
    written: int = 0
    rejections: Counter[str] = field(default_factory=Counter)
    branches: Counter[str] = field(default_factory=Counter)
    difficulty: Counter[str] = field(default_factory=Counter)
    verification_levels: Counter[str] = field(default_factory=Counter)
    seen_structures: set[str] = field(default_factory=set)
    skipped: Counter[str] = field(default_factory=Counter)

    def record_attempt(self) -> None:
        self.attempted += 1

    def record_verified(self, *, structure_hash: str) -> None:
        self.verified += 1
        self.seen_structures.add(structure_hash)

    def record_rejection(self, reason: str) -> None:
        self.rejections[reason] += 1

    def record_skip(self, reason: str) -> None:
        self.skipped[reason] += 1

    def record_written(
        self,
        *,
        branch_name: str,
        difficulty: int,
        verification_level: str,
    ) -> None:
        self.written += 1
        self.branches[branch_name] += 1
        self.difficulty[str(difficulty)] += 1
        self.verification_levels[verification_level] += 1

    @property
    def verification_yield(self) -> float:
        return self.verified / self.attempted if self.attempted else 0.0

    @property
    def unique_structure_rate(self) -> float:
        return len(self.seen_structures) / self.verified if self.verified else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "verified": self.verified,
            "written": self.written,
            "verification_yield": self.verification_yield,
            "unique_structure_rate": self.unique_structure_rate,
            "unique_structures": len(self.seen_structures),
            "rejections": dict(sorted(self.rejections.items())),
            "skipped": dict(sorted(self.skipped.items())),
            "rows_by_branch": dict(sorted(self.branches.items())),
            "difficulty_histogram": dict(sorted(self.difficulty.items())),
            "verification_levels": dict(sorted(self.verification_levels.items())),
        }


@dataclass(frozen=True, slots=True)
class WindowResult:
    attempts: int
    unique_structures: int
    unique_structure_rate: float


class SaturationTracker:
    """Track novelty in fixed-size windows and flag two consecutive low windows."""

    def __init__(
        self,
        *,
        window_size: int = 1000,
        threshold: float = 0.15,
        consecutive_windows: int = 2,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be positive")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.window_size = window_size
        self.threshold = threshold
        self.consecutive_windows = consecutive_windows
        self._seen: set[str] = set()
        self._window: deque[bool] = deque(maxlen=window_size)
        self.low_windows = 0
        self.saturated = False
        self.window_results: list[WindowResult] = []

    def add(self, structure_hash: str) -> WindowResult | None:
        is_new = structure_hash not in self._seen
        self._seen.add(structure_hash)
        self._window.append(is_new)
        if len(self._window) < self.window_size:
            return None

        unique_count = sum(self._window)
        result = WindowResult(
            attempts=len(self._window),
            unique_structures=unique_count,
            unique_structure_rate=unique_count / len(self._window),
        )
        self.window_results.append(result)
        if result.unique_structure_rate < self.threshold:
            self.low_windows += 1
        else:
            self.low_windows = 0
        if self.low_windows >= self.consecutive_windows:
            self.saturated = True
        self._window.clear()
        return result


def aggregate_manifests(manifests: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {
        "runs": len(manifests),
        "attempted": 0,
        "verified": 0,
        "written": 0,
        "rejections": Counter[str](),
        "skipped": Counter[str](),
        "rows_by_branch": Counter[str](),
        "verification_levels": Counter[str](),
    }
    for manifest in manifests:
        stats = manifest.get("stats", {})
        totals["attempted"] += int(stats.get("attempted", 0))
        totals["verified"] += int(stats.get("verified", 0))
        totals["written"] += int(stats.get("written", 0))
        totals["rejections"].update(stats.get("rejections", {}))
        totals["skipped"].update(stats.get("skipped", {}))
        totals["rows_by_branch"].update(stats.get("rows_by_branch", {}))
        totals["verification_levels"].update(stats.get("verification_levels", {}))
    return {
        **{key: value for key, value in totals.items() if not isinstance(value, Counter)},
        "rejections": dict(sorted(totals["rejections"].items())),
        "skipped": dict(sorted(totals["skipped"].items())),
        "rows_by_branch": dict(sorted(totals["rows_by_branch"].items())),
        "verification_levels": dict(sorted(totals["verification_levels"].items())),
    }
