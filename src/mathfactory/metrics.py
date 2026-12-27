"""Generation-quality metrics and diminishing-returns detection."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RunStats:
    attempted: int = 0
    verified: int = 0
    written: int = 0
    unique_structures: int = 0
    rejections: Counter[str] = field(default_factory=Counter)
    branches: Counter[str] = field(default_factory=Counter)
    difficulty: Counter[str] = field(default_factory=Counter)
    verification_levels: Counter[str] = field(default_factory=Counter)
    skipped: Counter[str] = field(default_factory=Counter)

    def record_attempt(self) -> None:
        self.attempted += 1

    def record_verified(self, *, is_new: bool = True) -> None:
        self.verified += 1
        if is_new:
            self.unique_structures += 1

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
        return self.unique_structures / self.verified if self.verified else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "verified": self.verified,
            "written": self.written,
            "verification_yield": self.verification_yield,
            "unique_structure_rate": self.unique_structure_rate,
            "unique_structures": self.unique_structures,
            "rejections": dict(sorted(self.rejections.items())),
            "skipped": dict(sorted(self.skipped.items())),
            "rows_by_branch": dict(sorted(self.branches.items())),
            "difficulty_histogram": dict(sorted(self.difficulty.items())),
            "verification_levels": dict(sorted(self.verification_levels.items())),
        }

    def to_snapshot(self) -> dict[str, Any]:
        """Return a compact per-batch snapshot with no per-row history."""

        return {
            "attempted": self.attempted,
            "verified": self.verified,
            "written": self.written,
            "unique_structures": self.unique_structures,
            "rejections": dict(self.rejections),
            "branches": dict(self.branches),
            "difficulty": dict(self.difficulty),
            "verification_levels": dict(self.verification_levels),
            "skipped": dict(self.skipped),
        }

    @classmethod
    def from_snapshot(cls, data: dict[str, Any]) -> RunStats:
        return cls(
            attempted=int(data.get("attempted", 0)),
            verified=int(data.get("verified", 0)),
            written=int(data.get("written", 0)),
            unique_structures=int(data.get("unique_structures", 0)),
            rejections=Counter(data.get("rejections", {})),
            branches=Counter(data.get("branches", {})),
            difficulty=Counter(data.get("difficulty", {})),
            verification_levels=Counter(data.get("verification_levels", {})),
            skipped=Counter(data.get("skipped", {})),
        )

    def merge_from(self, delta: RunStats) -> None:
        self.attempted += delta.attempted
        self.verified += delta.verified
        self.written += delta.written
        self.unique_structures += delta.unique_structures
        self.rejections.update(delta.rejections)
        self.branches.update(delta.branches)
        self.difficulty.update(delta.difficulty)
        self.verification_levels.update(delta.verification_levels)
        self.skipped.update(delta.skipped)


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
        novelty: Callable[[str], bool] | None = None,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be positive")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.window_size = window_size
        self.threshold = threshold
        self.consecutive_windows = consecutive_windows
        self._novelty = novelty
        self._seen: set[str] = set()
        self._window: deque[bool] = deque(maxlen=window_size)
        self.low_windows = 0
        self.saturated = False
        self.window_results: list[WindowResult] = []
        self.windows_observed = 0

    def add(self, structure_hash: str) -> WindowResult | None:
        if self._novelty is not None:
            is_new = self._novelty(structure_hash)
        else:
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
        self.window_results = self.window_results[-5:]
        self.windows_observed += 1
        if result.unique_structure_rate < self.threshold:
            self.low_windows += 1
        else:
            self.low_windows = 0
        if self.low_windows >= self.consecutive_windows:
            self.saturated = True
        self._window.clear()
        return result

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "window": list(self._window),
            "low_windows": self.low_windows,
            "saturated": self.saturated,
            "windows_observed": self.windows_observed,
            "window_results": [
                {
                    "attempts": result.attempts,
                    "unique_structures": result.unique_structures,
                    "unique_structure_rate": result.unique_structure_rate,
                }
                for result in self.window_results
            ],
            "seen": sorted(self._seen) if self._novelty is None else [],
        }

    @classmethod
    def from_snapshot(
        cls,
        data: dict[str, Any],
        *,
        window_size: int = 1000,
        threshold: float = 0.15,
        consecutive_windows: int = 2,
        novelty: Callable[[str], bool] | None = None,
    ) -> SaturationTracker:
        tracker = cls(
            window_size=window_size,
            threshold=threshold,
            consecutive_windows=consecutive_windows,
            novelty=novelty,
        )
        tracker._window = deque(data.get("window", []), maxlen=window_size)
        tracker.low_windows = int(data.get("low_windows", 0))
        tracker.saturated = bool(data.get("saturated", False))
        tracker.windows_observed = int(data.get("windows_observed", 0))
        tracker.window_results = [
            WindowResult(
                attempts=int(result["attempts"]),
                unique_structures=int(result["unique_structures"]),
                unique_structure_rate=float(result["unique_structure_rate"]),
            )
            for result in data.get("window_results", [])
        ]
        tracker._seen = set(data.get("seen", []))
        return tracker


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
