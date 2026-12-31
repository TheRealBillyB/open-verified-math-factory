"""Verified-only ZSTD Parquet export and deterministic row construction."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .models import (
    SCHEMA_VERSION,
    DatasetRecord,
    GeneratedProblem,
    VerificationLevel,
    VerificationResult,
)
from .seeding import deterministic_problem_id
from .spec import canonical_spec_json, spec_fingerprint
from .verification import (
    candidate_answer_sha256,
    problem_fingerprint,
    steps_fingerprint,
)

DATASET_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("tier", pa.string(), nullable=False),
        pa.field("msc_primary", pa.string(), nullable=False),
        pa.field("msc_codes", pa.list_(pa.string()), nullable=False),
        pa.field("branch_name", pa.string(), nullable=False),
        pa.field("is_cross_branch", pa.bool_(), nullable=False),
        pa.field("difficulty", pa.int8(), nullable=False),
        pa.field("framing_type", pa.string(), nullable=False),
        pa.field("problem", pa.string(), nullable=False),
        pa.field("problem_spec", pa.string(), nullable=True),
        pa.field("spec_hash", pa.string(), nullable=True),
        pa.field("solution_steps", pa.list_(pa.string()), nullable=False),
        pa.field("final_answer", pa.string(), nullable=False),
        pa.field("answer_format", pa.string(), nullable=False),
        pa.field("verification_level", pa.string(), nullable=False),
        pa.field("verifier_id", pa.string(), nullable=False),
        pa.field("generator_id", pa.string(), nullable=False),
        pa.field("seed", pa.int64(), nullable=False),
        pa.field("structure_hash", pa.string(), nullable=False),
        pa.field("provenance", pa.string(), nullable=False),
        pa.field("has_diagram", pa.bool_(), nullable=False),
        pa.field("diagram_svg", pa.string(), nullable=True),
        pa.field(
            "diagram_png",
            pa.struct(
                [
                    pa.field("bytes", pa.binary(), nullable=False),
                    pa.field("path", pa.string(), nullable=True),
                ]
            ),
            nullable=True,
        ),
    ],
    metadata={
        b"mathfactory_schema_version": SCHEMA_VERSION.encode("ascii"),
        b"mathfactory_diagram_png_format": b"huggingface_image_struct_v1",
        b"huggingface": json.dumps(
            {
                "info": {
                    "features": {
                        "diagram_png": {"_type": "Image"},
                    }
                }
            },
            separators=(",", ":"),
        ).encode("utf-8"),
    },
)


def build_dataset_record(
    generated: GeneratedProblem,
    verification: VerificationResult,
    *,
    split: str,
    has_diagram: bool = False,
    diagram_svg: str | None = None,
    diagram_png: bytes | None = None,
) -> DatasetRecord:
    if not verification.passed:
        raise ValueError("unverified rows cannot enter dataset storage")
    if verification.verifier_id != generated.verifier_id:
        raise ValueError("verification result came from a different verifier")
    expected_candidate_hash = candidate_answer_sha256(generated.problem.final_answer)
    if verification.candidate_answer_sha256 != expected_candidate_hash:
        raise ValueError("verification does not certify the stored final answer")
    expected_problem_hash = problem_fingerprint(generated.problem.problem)
    if verification.problem_sha256 != expected_problem_hash:
        raise ValueError("verification does not certify the stored problem")
    expected_steps_hash = steps_fingerprint(generated.problem.solution_steps)
    if generated.problem.solution_steps:
        if verification.steps_sha256 != expected_steps_hash:
            raise ValueError("verification does not certify the stored solution steps")
    elif verification.steps_sha256 not in {None, steps_fingerprint(())}:
        raise ValueError("verification steps do not match the stored empty steps")
    expected_spec_hash = generated.problem.spec_hash
    if verification.problem_spec_sha256 != expected_spec_hash:
        raise ValueError("verification does not certify the stored problem_spec")
    if (
        generated.problem.problem_spec is not None
        and spec_fingerprint(generated.problem.problem_spec) != generated.problem.spec_hash
    ):
        raise ValueError("problem_spec does not match its spec_hash")
    if verification.verification_level not in {
        VerificationLevel.L2_ANSWER_SYMBOLIC,
        VerificationLevel.L3_STEPS_SYMBOLIC,
        VerificationLevel.L4_FORMAL_PROOF,
    }:
        raise ValueError("row does not meet the minimum symbolic verification level")
    if generated.problem.solution_steps and verification.verification_level not in {
        VerificationLevel.L3_STEPS_SYMBOLIC,
        VerificationLevel.L4_FORMAL_PROOF,
    }:
        raise ValueError("stored solution steps were not verified at L3 or L4")
    if (
        verification.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
        and not generated.problem.solution_steps
    ):
        raise ValueError("L3 row has no solution steps")
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    if has_diagram:
        if not diagram_svg or diagram_png is None:
            raise ValueError("diagram rows require both SVG and PNG payloads")
        if not diagram_png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("diagram PNG payload has an invalid header")
    elif diagram_svg is not None or diagram_png is not None:
        raise ValueError("non-diagram rows cannot carry diagram payloads")

    problem = generated.problem
    problem_spec_json = (
        canonical_spec_json(problem.problem_spec) if problem.problem_spec is not None else None
    )
    return DatasetRecord(
        id=deterministic_problem_id(
            generator_id=generated.generator_id,
            seed=generated.seed,
            problem=problem.problem,
            final_answer=problem.final_answer,
        ),
        split=split,
        tier="tier1_symbolic",
        msc_primary=problem.msc_primary,
        msc_codes=problem.msc_codes,
        branch_name=problem.branch_name,
        is_cross_branch=len({code[:2] for code in problem.msc_codes}) > 1,
        difficulty=problem.difficulty,
        framing_type=problem.framing_type,
        problem=problem.problem,
        problem_spec=problem_spec_json,
        spec_hash=problem.spec_hash,
        solution_steps=problem.solution_steps,
        final_answer=problem.final_answer,
        answer_format=problem.answer_format,
        verification_level=verification.verification_level.value,
        verifier_id=generated.verifier_id,
        generator_id=generated.generator_id,
        seed=generated.seed,
        structure_hash=generated.structure_hash,
        provenance="programmatic_only",
        has_diagram=has_diagram,
        diagram_svg=diagram_svg,
        diagram_png=({"bytes": diagram_png, "path": None} if diagram_png is not None else None),
    )


@dataclass(frozen=True, slots=True)
class PendingShard:
    temporary_path: Path
    final_path: Path
    row_count: int
    sha256: str


class VerifiedParquetWriter:
    """Buffer verified records and roll them into ZSTD-compressed shards."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        rows_per_shard: int = 100_000,
        compression_level: int = 9,
        auto_flush: bool = True,
        start_shard_index: int = 0,
    ) -> None:
        if rows_per_shard < 1:
            raise ValueError("rows_per_shard must be positive")
        if start_shard_index < 0:
            raise ValueError("start_shard_index cannot be negative")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rows_per_shard = rows_per_shard
        self.compression_level = compression_level
        self.auto_flush = auto_flush
        self._buffer: list[dict[str, Any]] = []
        self._shard_index = start_shard_index
        self._pending: PendingShard | None = None
        self.files: list[Path] = []

    def write(
        self,
        generated: GeneratedProblem,
        verification: VerificationResult,
        *,
        split: str,
        has_diagram: bool = False,
        diagram_svg: str | None = None,
        diagram_png: bytes | None = None,
    ) -> DatasetRecord:
        record = build_dataset_record(
            generated,
            verification,
            split=split,
            has_diagram=has_diagram,
            diagram_svg=diagram_svg,
            diagram_png=diagram_png,
        )
        self._buffer.append(record.to_dict())
        if self.auto_flush and len(self._buffer) >= self.rows_per_shard:
            self.flush()
        return record

    def prepare_flush(self) -> PendingShard | None:
        """Write the current buffer to a temporary shard without publishing it."""

        if self._pending is not None:
            raise RuntimeError("a shard is already awaiting commit")
        if not self._buffer:
            return None
        path = self.output_dir / f"part-{self._shard_index:05d}.parquet"
        temporary = path.with_suffix(".parquet.tmp")
        if path.exists() or temporary.exists():
            raise FileExistsError(f"refusing to overwrite existing shard: {path}")
        table = pa.Table.from_pylist(self._buffer, schema=DATASET_SCHEMA)
        pq.write_table(
            table,
            temporary,
            compression="zstd",
            compression_level=self.compression_level,
            use_dictionary=True,
        )
        pending = PendingShard(
            temporary_path=temporary,
            final_path=path,
            row_count=len(self._buffer),
            sha256=sha256_file(temporary),
        )
        self._pending = pending
        return pending

    def commit_pending(self, pending: PendingShard) -> Path:
        """Atomically publish a prepared shard and clear the buffer."""

        if self._pending is not pending:
            raise ValueError("pending shard does not belong to this writer")
        pending.temporary_path.replace(pending.final_path)
        self.files.append(pending.final_path)
        self._buffer.clear()
        self._shard_index += 1
        self._pending = None
        return pending.final_path

    def discard_pending(self, pending: PendingShard) -> None:
        """Discard an unpublished shard after a failed transaction."""

        if self._pending is not pending:
            raise ValueError("pending shard does not belong to this writer")
        if pending.temporary_path.exists():
            pending.temporary_path.unlink()
        self._pending = None

    def flush(self) -> Path | None:
        pending = self.prepare_flush()
        if pending is None:
            return None
        return self.commit_pending(pending)

    def close(self) -> list[Path]:
        if self._pending is not None:
            self.commit_pending(self._pending)
        self.flush()
        return list(self.files)


def next_shard_index(output_dir: str | Path) -> int:
    """Return the next unused part index for a run directory."""

    highest = -1
    for path in Path(output_dir).glob("part-*.parquet"):
        try:
            index = int(path.stem.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        highest = max(highest, index)
    return highest + 1


def read_parquet_rows(path: str | Path) -> list[dict[str, Any]]:
    table = pq.read_table(path)
    return table.to_pylist()


def validate_parquet_split_isolation(
    paths: Iterable[str | Path],
) -> dict[str, int]:
    """Check train/test structure disjointness over exported Parquet rows."""

    train: set[str] = set()
    test: set[str] = set()
    file_count = 0
    row_count = 0
    for path in paths:
        file_count += 1
        table = pq.read_table(path, columns=["structure_hash", "split"])
        for row in table.to_pylist():
            row_count += 1
            structure_hash = str(row["structure_hash"])
            split = row["split"]
            if split == "train":
                train.add(structure_hash)
            elif split == "test":
                test.add(structure_hash)
            else:
                raise ValueError(f"unknown split value: {split!r}")
    overlap = train & test
    if overlap:
        raise AssertionError(
            f"structure_hash leakage across exported rows: {len(overlap)} structures"
        )
    return {
        "files": file_count,
        "rows": row_count,
        "train_structures": len(train),
        "test_structures": len(test),
        "overlap": 0,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
