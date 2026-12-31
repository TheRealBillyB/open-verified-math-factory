from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from ..registry import register_verifier
from ..verification import CandidateParseError, parse_json_answer
from .batch4_common import step_text, verify_optional_steps
from .spec_base import SpecVerifierBase
from .wave2_common import parse_bounded_fraction


def _linear_program_steps(
    a: int,
    b: int,
    c: int,
    p: int,
    q: int,
) -> tuple[str, ...]:
    vertices = [
        (Fraction(0), Fraction(0)),
        (Fraction(c, a), Fraction(0)),
        (Fraction(0), Fraction(c, b)),
    ]
    values = [p * x + q * y for x, y in vertices]
    best_index = max(range(len(vertices)), key=lambda index: values[index])
    x, y = vertices[best_index]
    return (
        step_text(
            "feasible_vertices",
            vertices=[
                {
                    "x": str(vertex_x),
                    "y": str(vertex_y),
                    "objective": str(value),
                }
                for (vertex_x, vertex_y), value in zip(vertices, values, strict=True)
            ],
        ),
        step_text(
            "optimal_vertex",
            x=str(x),
            y=str(y),
            objective=str(values[best_index]),
        ),
    )


def _fraction(value: object) -> Fraction:
    if isinstance(value, bool):
        raise CandidateParseError("boolean is not an exact rational")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        parsed = parse_bounded_fraction(value)
        if parsed is None:
            raise CandidateParseError("invalid rational value")
        return parsed
    raise CandidateParseError("expected an exact rational")


@register_verifier
class LinearProgramVerifier(SpecVerifierBase):
    verifier_id = "msc90_linear_program_verifier_v1"

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> object:
        a, b, c, p, q = self._parse_spec(spec)
        candidate = parse_json_answer(candidate_answer)
        if not isinstance(candidate, dict):
            raise CandidateParseError("candidate must be a JSON object")
        if set(candidate) != {"x", "y", "objective"}:
            raise CandidateParseError("candidate must contain x, y, and objective")
        x = _fraction(candidate["x"])
        y = _fraction(candidate["y"])
        objective = _fraction(candidate["objective"])

        if x < 0 or y < 0 or a * x + b * y > c:
            raise CandidateParseError("candidate is not feasible")
        if p * x + q * y != objective:
            raise CandidateParseError("objective does not match the candidate point")

        vertices = [
            (Fraction(0), Fraction(0)),
            (Fraction(c, a), Fraction(0)),
            (Fraction(0), Fraction(c, b)),
        ]
        optimum = max(p * vx + q * vy for vx, vy in vertices)
        if objective != optimum:
            raise CandidateParseError("candidate is not optimal")
        level, step_checks = verify_optional_steps(steps, _linear_program_steps(a, b, c, p, q))
        return self._result(
            passed=True,
            candidate_answer=candidate_answer,
            steps=steps,
            verification_level=level,
            checks=("candidate_feasible", "vertex_optimum_matches", *step_checks),
        )

    @staticmethod
    def _parse_spec(spec: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
        if not isinstance(spec, Mapping):
            raise CandidateParseError("problem_spec must be an object")
        if spec.get("spec_version") != 1:
            raise CandidateParseError("unsupported problem_spec version")
        if spec.get("task_type") != "linear_program_triangle":
            raise CandidateParseError("unexpected task_type for LP verifier")
        inputs = spec.get("inputs")
        if not isinstance(inputs, Mapping):
            raise CandidateParseError("problem_spec inputs must be an object")
        values = []
        for key in ("a", "b", "c", "p", "q"):
            value = inputs.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise CandidateParseError(f"{key} must be a positive integer")
            values.append(value)
        return values[0], values[1], values[2], values[3], values[4]
