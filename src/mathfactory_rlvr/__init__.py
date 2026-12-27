"""Standalone-facing RLVR verification API.

This package is co-located with the factory during Phase 0. It exposes a small
row-and-candidate interface and does not import the CLI or dataset exporter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from mathfactory.models import RawProblem, VerificationResult
from mathfactory.registry import create_verifier
from mathfactory.spec import parse_spec_json
from mathfactory.verification import candidate_answer_sha256


def _problem_from_row(row: Mapping[str, Any]) -> RawProblem:
    msc_codes = tuple(row.get("msc_codes") or (row.get("msc_primary", ""),))
    raw_spec = row.get("problem_spec")
    if isinstance(raw_spec, str):
        problem_spec = parse_spec_json(raw_spec)
    elif isinstance(raw_spec, Mapping):
        problem_spec = dict(raw_spec)
    else:
        problem_spec = None
    spec_hash = row.get("spec_hash")
    return RawProblem(
        problem=str(row["problem"]),
        final_answer=str(row.get("final_answer", "")),
        answer_format=str(row["answer_format"]),
        msc_codes=msc_codes,
        msc_primary=str(row.get("msc_primary", msc_codes[0])),
        branch_name=str(row.get("branch_name", "unknown")),
        difficulty=int(row.get("difficulty", 1)),
        framing_type=str(row.get("framing_type", "symbolic")),
        solution_steps=tuple(row.get("solution_steps") or ()),
        structure_key=str(row.get("structure_hash", "row-structure")),
        problem_spec=problem_spec,
        spec_hash=str(spec_hash) if spec_hash is not None else None,
    )


def verify_answer_details(
    row: Mapping[str, Any],
    candidate: str,
    steps: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return a detailed answer-only or step-aware verification result."""

    verifier_id = str(row.get("verifier_id", "unknown"))
    try:
        problem = _problem_from_row(row)
    except Exception as exc:
        return VerificationResult(
            passed=False,
            verifier_id=verifier_id,
            candidate_answer_sha256=candidate_answer_sha256(candidate),
            errors=(f"invalid problem row: {exc}",),
        ).to_dict()

    verifier = create_verifier(verifier_id)
    result = verifier.verify(problem, candidate, steps=steps)
    return result.to_dict()


def verify_answer(
    row: Mapping[str, Any],
    candidate: str,
    steps: Sequence[str] | None = None,
) -> bool:
    """Return True only if the candidate passes the row's declared verifier."""

    return bool(verify_answer_details(row, candidate, steps=steps)["passed"])


__all__ = ["verify_answer", "verify_answer_details"]
