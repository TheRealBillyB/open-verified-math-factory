from __future__ import annotations

import json
import random
from typing import Any

from ..models import RawProblem
from ..registry import register_generator
from .batch4_common import step_text


def _hamming_steps(received: list[int]) -> tuple[str, ...]:
    corrected = list(received)
    syndrome1 = corrected[0] ^ corrected[2] ^ corrected[4] ^ corrected[6]
    syndrome2 = corrected[1] ^ corrected[2] ^ corrected[5] ^ corrected[6]
    syndrome4 = corrected[3] ^ corrected[4] ^ corrected[5] ^ corrected[6]
    error_position = syndrome1 + 2 * syndrome2 + 4 * syndrome4
    if error_position:
        corrected[error_position - 1] ^= 1
    data = [corrected[2], corrected[4], corrected[5], corrected[6]]
    return (
        step_text(
            "syndrome_bits",
            s1=syndrome1,
            s2=syndrome2,
            s4=syndrome4,
            error_position=error_position,
        ),
        step_text(
            "corrected_word",
            corrected=corrected,
            data=data,
        ),
    )


@register_generator
class HammingCodeGenerator:
    generator_id = "msc94_hamming74_v1"
    verifier_id = "msc94_hamming74_verifier_v1"
    msc_codes = ("94B05",)
    msc_primary = "94"
    branch_name = "coding_theory"
    difficulty_range = (1, 10)
    framing_type = "symbolic"
    structure_family = "msc94_hamming74_family"
    seed_scope = "msc94_hamming74_family"

    def _build_spec(
        self,
        rng: random.Random,
        difficulty: int,
    ) -> tuple[dict[str, Any], str, tuple[str, ...], str]:
        data = [rng.getrandbits(1) for _ in range(4)]
        d0, d1, d2, d3 = data
        parity1 = d0 ^ d1 ^ d3
        parity2 = d0 ^ d2 ^ d3
        parity4 = d1 ^ d2 ^ d3
        codeword = [parity1, parity2, d0, parity4, d1, d2, d3]
        error_position = rng.randint(0, 7)
        received = list(codeword)
        if error_position:
            received[error_position - 1] ^= 1
        spec = {
            "spec_version": 1,
            "task_type": "hamming74_decode",
            "inputs": {"received": received},
            "answer_schema": {
                "kind": "json_object",
                "fields": ["data", "error_position"],
            },
        }
        answer = json.dumps(
            {"data": data, "error_position": error_position},
            sort_keys=True,
            separators=(",", ":"),
        )
        structure_key = f"hamming74:received={tuple(received)}"
        return spec, answer, _hamming_steps(received), structure_key

    def _render(self, spec: dict[str, Any]) -> str:
        received = spec["inputs"]["received"]
        return (
            "Decode the Hamming(7,4) word "
            f"{received} using even parity with parity positions 1, 2, and 4; "
            "data positions are 3, 5, 6, and 7 in that order. "
            "Return a JSON object with keys data (the four data bits) and "
            "error_position (the 1-based error position, or 0 if there is no error)."
        )

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        spec, answer, steps, structure_key = self._build_spec(rng, difficulty)
        return RawProblem(
            problem=self._render(spec),
            final_answer=answer,
            answer_format="json",
            msc_codes=self.msc_codes,
            msc_primary=self.msc_primary,
            branch_name=self.branch_name,
            difficulty=difficulty,
            framing_type=self.framing_type,
            solution_steps=steps,
            structure_key=structure_key,
            structure_family=self.structure_family,
            problem_spec=spec,
        )


@register_generator
class HammingCodeWordProblemGenerator(HammingCodeGenerator):
    generator_id = "msc94_hamming74_word_v1"
    framing_type = "word_problem"

    def _render(self, spec: dict[str, Any]) -> str:
        received = spec["inputs"]["received"]
        return (
            "A 4-bit message was sent using a Hamming(7,4) code with even "
            f"parity, but the received word is {received}. The parity positions "
            "are 1, 2, and 4, and data positions are 3, 5, 6, and 7 in that "
            "order. Correct at most one bit error. Return a JSON object with "
            "keys data (the four original data bits) and error_position "
            "(the 1-based error position, or 0 for none)."
        )
