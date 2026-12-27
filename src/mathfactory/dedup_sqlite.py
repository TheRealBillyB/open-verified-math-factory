"""SQLite-backed deterministic deduplication for Wave 1 scale."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pyarrow.parquet as pq

from .dedup import (
    DedupDecision,
    SplitAssigner,
    exact_problem_hash,
    hamming_distance,
    simhash64,
)
from .metrics import RunStats
from .storage import sha256_file

SQLITE_DEDUP_SCHEMA_VERSION = "5"


def _hex_to_blob(value: str) -> bytes:
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError("expected a hexadecimal SHA-256 digest") from exc
    if len(raw) != 32:
        raise ValueError("expected a 32-byte SHA-256 digest")
    return raw


def _fingerprint_to_blob(value: int) -> bytes:
    """Encode the full unsigned 64-bit SimHash range for SQLite."""

    if not 0 <= value < (1 << 64):
        raise ValueError("fingerprint must fit in an unsigned 64-bit integer")
    return value.to_bytes(8, "big", signed=False)


def _fingerprint_from_blob(value: bytes | memoryview) -> int:
    return int.from_bytes(value, "big", signed=False)


class SQLiteDedupGate:
    """Single-writer, transactional dedup sink backed by SQLite."""

    def __init__(
        self,
        path: str | Path,
        *,
        framing_cap: int = 5,
        near_duplicate_distance: int = 3,
        split_assigner: SplitAssigner | None = None,
        distinct_framings_only: bool = True,
    ) -> None:
        if framing_cap < 1:
            raise ValueError("framing_cap must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.framing_cap = framing_cap
        self.near_duplicate_distance = near_duplicate_distance
        self.distinct_framings_only = distinct_framings_only
        self.split_assigner = split_assigner or SplitAssigner()
        self._connection = sqlite3.connect(self.path, isolation_level=None)
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = NORMAL")
        self._connection.execute("PRAGMA temp_store = MEMORY")
        self._in_batch = False
        self._run_id: str | None = None
        self._create_schema()

    def _create_schema(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS exact_hashes (
                exact_hash BLOB PRIMARY KEY
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS structures (
                structure_hash BLOB PRIMARY KEY,
                split TEXT NOT NULL,
                row_count INTEGER NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS structure_framings (
                structure_hash BLOB NOT NULL,
                framing_type TEXT NOT NULL,
                PRIMARY KEY (structure_hash, framing_type)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS structure_fingerprints (
                structure_hash BLOB NOT NULL,
                fingerprint BLOB NOT NULL,
                PRIMARY KEY (structure_hash, fingerprint)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS verified_structures (
                run_id TEXT NOT NULL,
                structure_hash BLOB NOT NULL,
                PRIMARY KEY (run_id, structure_hash)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS generator_structures (
                run_id TEXT NOT NULL,
                generator_id TEXT NOT NULL,
                structure_hash BLOB NOT NULL,
                PRIMARY KEY (run_id, generator_id, structure_hash)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS saturation_state (
                run_id TEXT NOT NULL,
                generator_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                PRIMARY KEY (run_id, generator_id)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                run_id TEXT,
                batch_index INTEGER NOT NULL,
                shard_path TEXT,
                shard_sha256 TEXT,
                row_count INTEGER NOT NULL,
                committed_at TEXT NOT NULL,
                published INTEGER NOT NULL DEFAULT 0,
                stats_json TEXT
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                resume_config_sha256 TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                manifest_path TEXT,
                stats_json TEXT
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS idx_batches_shard_path
                ON batches(shard_path);
            """
        )
        row = self._connection.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
        if row is None:
            self._connection.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?)",
                (SQLITE_DEDUP_SCHEMA_VERSION,),
            )
        elif row[0] != SQLITE_DEDUP_SCHEMA_VERSION:
            raise ValueError(f"unsupported SQLite dedup schema version: {row[0]!r}")
        self._check_or_set_meta("split_seed", str(self.split_assigner.seed))
        self._check_or_set_meta(
            "split_test_fraction",
            str(self.split_assigner.test_fraction),
        )

    def _check_or_set_meta(self, key: str, expected: str) -> None:
        row = self._connection.execute(
            "SELECT value FROM meta WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            self._connection.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?)",
                (key, expected),
            )
        elif row[0] != expected:
            raise ValueError(f"SQLite dedup database {key} mismatch: {row[0]!r} != {expected!r}")

    def begin_batch(self) -> None:
        if self._in_batch:
            raise RuntimeError("a dedup batch is already active")
        self._connection.execute("BEGIN IMMEDIATE")
        self._in_batch = True

    def commit_batch(
        self,
        *,
        batch_id: str | None = None,
        batch_index: int | None = None,
        shard_path: str | None = None,
        shard_sha256: str | None = None,
        row_count: int = 0,
        committed_at: str | None = None,
        run_id: str | None = None,
        stats_json: str | None = None,
    ) -> None:
        if not self._in_batch:
            raise RuntimeError("no active dedup batch")
        if batch_id is not None:
            if batch_index is None or committed_at is None:
                raise ValueError("batch_index and committed_at are required")
            if run_id is None:
                run_id = batch_id.rsplit(":", 1)[0]
            self._connection.execute(
                """
                INSERT INTO batches(
                    batch_id, run_id, batch_index, shard_path, shard_sha256,
                    row_count, committed_at, published, stats_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    batch_id,
                    run_id,
                    batch_index,
                    shard_path,
                    shard_sha256,
                    row_count,
                    committed_at,
                    stats_json,
                ),
            )
        self._connection.commit()
        self._in_batch = False

    def rollback_batch(self) -> None:
        if not self._in_batch:
            return
        self._connection.rollback()
        self._in_batch = False

    def check_and_add(
        self,
        *,
        problem_text: str,
        structure_hash: str,
        framing_type: str,
    ) -> DedupDecision:
        if not self._in_batch:
            self.begin_batch()
            try:
                decision = self._check_and_add_in_transaction(
                    problem_text=problem_text,
                    structure_hash=structure_hash,
                    framing_type=framing_type,
                )
            except Exception:
                self.rollback_batch()
                raise
            if decision.accepted:
                self.commit_batch()
            else:
                self.rollback_batch()
            return decision
        return self._check_and_add_in_transaction(
            problem_text=problem_text,
            structure_hash=structure_hash,
            framing_type=framing_type,
        )

    def _check_and_add_in_transaction(
        self,
        *,
        problem_text: str,
        structure_hash: str,
        framing_type: str,
    ) -> DedupDecision:
        exact_blob = _hex_to_blob(exact_problem_hash(problem_text))
        structure_blob = _hex_to_blob(structure_hash)
        row = self._connection.execute(
            "SELECT split, row_count FROM structures WHERE structure_hash = ?",
            (structure_blob,),
        ).fetchone()
        split = row[0] if row is not None else self.split_assigner.split_for(structure_hash)

        if self._connection.execute(
            "SELECT 1 FROM exact_hashes WHERE exact_hash = ?",
            (exact_blob,),
        ).fetchone():
            return DedupDecision(False, "exact_duplicate", structure_hash=structure_hash)

        if row is not None:
            row_count = int(row[1])
            if row_count >= self.framing_cap:
                return DedupDecision(
                    False,
                    "framing_cap_reached",
                    split=split,
                    structure_hash=structure_hash,
                )
            if self.distinct_framings_only:
                framings = {
                    str(value[0])
                    for value in self._connection.execute(
                        "SELECT framing_type FROM structure_framings WHERE structure_hash = ?",
                        (structure_blob,),
                    )
                }
                if framing_type in framings:
                    return DedupDecision(
                        False,
                        "framing_type_already_used",
                        split=split,
                        structure_hash=structure_hash,
                    )

        fingerprint = simhash64(problem_text)
        fingerprint_blob = _fingerprint_to_blob(fingerprint)
        if row is not None:
            existing_fingerprints = self._connection.execute(
                "SELECT fingerprint FROM structure_fingerprints WHERE structure_hash = ?",
                (structure_blob,),
            ).fetchall()
            if any(
                hamming_distance(fingerprint, _fingerprint_from_blob(value[0]))
                <= self.near_duplicate_distance
                for value in existing_fingerprints
            ):
                return DedupDecision(
                    False,
                    "near_duplicate",
                    split=split,
                    structure_hash=structure_hash,
                )

        if row is None:
            self._connection.execute(
                "INSERT INTO structures(structure_hash, split, row_count) VALUES (?, ?, 0)",
                (structure_blob, split),
            )
        self._connection.execute(
            "INSERT OR IGNORE INTO structure_framings(structure_hash, framing_type) VALUES (?, ?)",
            (structure_blob, framing_type),
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO structure_fingerprints(structure_hash, fingerprint) "
            "VALUES (?, ?)",
            (structure_blob, fingerprint_blob),
        )
        self._connection.execute(
            "UPDATE structures SET row_count = row_count + 1 WHERE structure_hash = ?",
            (structure_blob,),
        )
        self._connection.execute(
            "INSERT INTO exact_hashes(exact_hash) VALUES (?)",
            (exact_blob,),
        )
        return DedupDecision(True, "accepted", split=split, structure_hash=structure_hash)

    def structure_count(self) -> int:
        row = self._connection.execute("SELECT COUNT(*) FROM structures").fetchone()
        return int(row[0])

    def set_run_context(self, run_id: str) -> None:
        self._run_id = run_id

    def mark_verified_structure(self, structure_hash: str) -> bool:
        if self._run_id is None:
            raise RuntimeError("run context is not set")
        cursor = self._connection.execute(
            "INSERT OR IGNORE INTO verified_structures(run_id, structure_hash) VALUES (?, ?)",
            (self._run_id, _hex_to_blob(structure_hash)),
        )
        return cursor.rowcount == 1

    def mark_attempt_structure(self, generator_id: str, structure_hash: str) -> bool:
        if self._run_id is None:
            raise RuntimeError("run context is not set")
        cursor = self._connection.execute(
            "INSERT OR IGNORE INTO generator_structures("
            "run_id, generator_id, structure_hash"
            ") VALUES (?, ?, ?)",
            (self._run_id, generator_id, _hex_to_blob(structure_hash)),
        )
        return cursor.rowcount == 1

    def save_saturation_state(
        self,
        run_id: str,
        snapshots: dict[str, dict[str, object]],
    ) -> None:
        if not self._in_batch:
            raise RuntimeError("saturation state must be saved inside a batch")
        for generator_id, snapshot in snapshots.items():
            self._connection.execute(
                "INSERT OR REPLACE INTO saturation_state("
                "run_id, generator_id, state_json"
                ") VALUES (?, ?, ?)",
                (
                    run_id,
                    generator_id,
                    json.dumps(snapshot, sort_keys=True, separators=(",", ":")),
                ),
            )

    def load_saturation_state(self, run_id: str) -> dict[str, dict[str, object]]:
        rows = self._connection.execute(
            "SELECT generator_id, state_json FROM saturation_state WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {str(generator_id): json.loads(state_json) for generator_id, state_json in rows}

    def get_run(self, run_id: str) -> dict[str, object] | None:
        row = self._connection.execute(
            "SELECT status, resume_config_sha256, config_json, manifest_path, "
            "started_at FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "status": str(row[0]),
            "resume_config_sha256": str(row[1]),
            "config_json": str(row[2]),
            "manifest_path": row[3],
            "started_at": str(row[4]),
        }

    def create_run(
        self,
        *,
        run_id: str,
        resume_config_sha256: str,
        config_json: str,
        started_at: str,
        manifest_path: str,
    ) -> None:
        self._connection.execute(
            "INSERT INTO runs("
            "run_id, resume_config_sha256, config_json, status, started_at, "
            "manifest_path"
            ") VALUES (?, ?, ?, 'running', ?, ?)",
            (run_id, resume_config_sha256, config_json, started_at, manifest_path),
        )

    def finish_run(
        self,
        *,
        run_id: str,
        finished_at: str,
        manifest_path: str,
        stats_json: str,
    ) -> None:
        self._connection.execute(
            "UPDATE runs SET status = 'complete', finished_at = ?, "
            "manifest_path = ?, stats_json = ? WHERE run_id = ?",
            (finished_at, manifest_path, stats_json, run_id),
        )

    def committed_batch_indices(self, run_id: str) -> set[int]:
        rows = self._connection.execute(
            "SELECT batch_index FROM batches WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {int(row[0]) for row in rows}

    def committed_shards_for_run(self, run_id: str) -> list[str]:
        rows = self._connection.execute(
            "SELECT shard_path FROM batches "
            "WHERE run_id = ? AND shard_path IS NOT NULL ORDER BY batch_index",
            (run_id,),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def load_run_stats(self, run_id: str) -> RunStats:
        stats = RunStats()
        rows = self._connection.execute(
            "SELECT stats_json FROM batches "
            "WHERE run_id = ? AND stats_json IS NOT NULL ORDER BY batch_index",
            (run_id,),
        ).fetchall()
        for (stats_json,) in rows:
            stats.merge_from(RunStats.from_snapshot(json.loads(stats_json)))
        return stats

    def committed_shards(self) -> list[tuple[str, str, str, int]]:
        rows = self._connection.execute(
            "SELECT batch_id, shard_path, shard_sha256, row_count FROM batches "
            "WHERE shard_path IS NOT NULL AND published = 0 "
            "ORDER BY batch_index"
        ).fetchall()
        return [
            (str(batch_id), str(path), str(digest), int(count))
            for batch_id, path, digest, count in rows
        ]

    def committed_shard_paths(self) -> set[str]:
        return {path for _, path, _, _ in self.committed_shards()}

    def mark_shard_published(self, batch_id: str) -> None:
        self._connection.execute(
            "UPDATE batches SET published = 1 WHERE batch_id = ?",
            (batch_id,),
        )

    def close(self) -> None:
        if self._in_batch:
            self.rollback_batch()
        self._connection.close()


def recover_committed_shards(gate: SQLiteDedupGate) -> None:
    """Finish publishing shards whose SQLite commit completed first."""

    for batch_id, shard_path, expected_sha256, expected_rows in gate.committed_shards():
        final_path = Path(shard_path)
        temporary_path = final_path.with_suffix(".parquet.tmp")
        if final_path.exists():
            if sha256_file(final_path) != expected_sha256:
                raise ValueError(f"committed shard hash mismatch: {final_path}")
            if pq.read_metadata(final_path).num_rows != expected_rows:
                raise ValueError(f"committed shard row count mismatch: {final_path}")
            gate.mark_shard_published(batch_id)
            continue
        if not temporary_path.exists():
            raise FileNotFoundError(f"committed shard is missing: {final_path}")
        if sha256_file(temporary_path) != expected_sha256:
            raise ValueError(f"temporary shard hash mismatch: {temporary_path}")
        temporary_path.replace(final_path)
        if pq.read_metadata(final_path).num_rows != expected_rows:
            raise ValueError(f"committed shard row count mismatch: {final_path}")
        gate.mark_shard_published(batch_id)


def cleanup_orphan_temporary_shards(
    root: str | Path,
    protected_paths: set[str] | frozenset[str] = frozenset(),
) -> int:
    """Remove uncommitted temporary shards without touching other runs."""

    removed = 0
    for temporary_path in Path(root).rglob("*.parquet.tmp"):
        final_path = temporary_path.with_suffix("").as_posix()
        if final_path in protected_paths:
            continue
        temporary_path.unlink()
        removed += 1
    return removed
