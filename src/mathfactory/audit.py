"""Small, commit-friendly generation audit manifests."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from . import __version__
from .metrics import RunStats
from .storage import sha256_file

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for distribution in ("sympy", "z3-solver", "pyarrow"):
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            versions[distribution] = "not-installed"
    return versions


def new_run_id(seed: int) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{timestamp}-seed{seed}"


def git_worktree_dirty() -> bool | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(result.stdout.strip())


def create_manifest(
    *,
    run_id: str,
    config: dict[str, Any],
    stats: RunStats,
    output_files: list[Path],
    started_at: str,
    finished_at: str,
    dedup_state: dict[str, Any] | None = None,
    saturation: dict[str, Any] | None = None,
    selftest_reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "manifest_version": "1.0",
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "mathfactory_version": __version__,
        "git_commit": git_commit(),
        "git_worktree_dirty": git_worktree_dirty(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dependency_versions(),
        "config": config,
        "stats": stats.to_dict(),
        "outputs": [
            {
                "path": path.as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in output_files
        ],
        "dedup": dedup_state,
        "saturation": saturation,
        "selftest": selftest_reports or [],
    }


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    return destination


def load_manifests(directory: str | Path) -> list[dict[str, Any]]:
    root = Path(directory)
    if not root.exists():
        return []
    manifests: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        if isinstance(value, dict):
            manifests.append(value)
    return manifests
