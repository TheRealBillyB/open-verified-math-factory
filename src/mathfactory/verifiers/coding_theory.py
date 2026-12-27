from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..models import VerificationLevel
from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .spec_base import SpecVerifierBase


@register_verifier
class HammingCodeVerifier(SpecVerifierBase):
    verifier_id = "msc94_hamming74_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        self.require_no_steps(steps)
        received = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict) or set(candidate) != {
            "data",
            "error_position",
        }:
            raise CandidateParseError("candidate must contain data and error_position")
        data = candidate["data"]
        error_position = candidate["error_position"]
        if (
            not isinstance(data, list)
            or len(data) != 4
            or any(bit not in (0, 1) or isinstance(bit, bool) for bit in data)
        ):
            raise CandidateParseError("data must contain four bits")
        if (
            isinstance(error_position, bool)
            or not isinstance(error_position, int)
            or not 0 <= error_position <= 7
        ):
            raise CandidateParseError("error_position must be an integer from 0 to 7")

        corrected = list(received)
        syndrome1 = corrected[0] ^ corrected[2] ^ corrected[4] ^ corrected[6]
        syndrome2 = corrected[1] ^ corrected[2] ^ corrected[5] ^ corrected[6]
        syndrome4 = corrected[3] ^ corrected[4] ^ corrected[5] ^ corrected[6]
        computed_position = syndrome1 + 2 * syndrome2 + 4 * syndrome4
        if computed_position:
            corrected[computed_position - 1] ^= 1
        expected_data = [corrected[2], corrected[4], corrected[5], corrected[6]]
        if error_position != computed_position or data != expected_data:
            raise CandidateParseError("candidate does not match Hamming decoding")

        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=VerificationLevel.L2_ANSWER_SYMBOLIC,
            checks=("syndrome_computed", "data_and_error_position_match"),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> list[int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "hamming74_decode":
            raise CandidateParseError("unexpected task_type for Hamming verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        received = inputs.get("received")
        if not isinstance(received, list) or len(received) != 7:
            raise CandidateParseError("received must contain seven bits")
        if any(bit not in (0, 1) or isinstance(bit, bool) for bit in received):
            raise CandidateParseError("received must contain only bits")
        return list(received)
