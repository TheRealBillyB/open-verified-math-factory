from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from mathfactory.dedup import SplitAssigner, make_structure_hash
from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for

FAMILIES: dict[str, tuple[str, str]] = {
    "msc34_44_laplace_ode_family": (
        "msc34_44_laplace_ode_v1",
        "msc34_44_laplace_ode_word_v1",
    ),
    "msc52_convex_hull_area_family": (
        "msc52_convex_hull_area_v1",
        "msc52_convex_hull_area_word_v1",
    ),
}

EXPECTED_STEPS = {
    "msc34_44_laplace_ode_family": (
        "transfer_function",
        "initial_conditions",
    ),
    "msc52_convex_hull_area_family": (
        "hull_vertices",
        "shoelace_area",
    ),
}

ALL_VARIANTS = tuple(generator_id for pair in FAMILIES.values() for generator_id in pair)
BASELINE_PATH = Path(tempfile.gettempdir()) / "opencode" / "l3_upgrade_batch2_baseline.json"


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_batch2_g_contract(generator_id: str, difficulty: int) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2050, seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)

    assert problem.solution_steps
    step_names = tuple(json.loads(step)["step"] for step in problem.solution_steps)
    assert step_names == EXPECTED_STEPS[generator.structure_family]
    for step in problem.solution_steps:
        parsed = json.loads(step)
        assert isinstance(parsed, dict) and "step" in parsed

    result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
    assert result.passed, result.errors
    assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
    assert "steps_verified" in result.checks

    l2 = verifier.verify(problem, problem.final_answer)
    assert l2.passed, l2.errors
    assert l2.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC

    assert not verifier.verify(
        problem,
        _mutated_candidate(problem),
        problem.solution_steps,
    ).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        (*problem.solution_steps, "extra unverified step"),
    ).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        tuple(reversed(problem.solution_steps)),
    ).passed
    assert not verifier.verify(
        problem,
        problem.final_answer,
        problem.solution_steps[:-1],
    ).passed
    for index in range(len(problem.solution_steps)):
        corrupted = list(problem.solution_steps)
        corrupted[index] = '{"step":"corrupted","value":-999999}'
        assert not verifier.verify(problem, problem.final_answer, corrupted).passed


@pytest.mark.parametrize("family,pair", tuple(FAMILIES.items()))
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_batch2_g_framing_parity(
    family: str,
    pair: tuple[str, str],
    difficulty: int,
) -> None:
    symbolic = create_generator(pair[0])
    word = create_generator(pair[1])
    seed = derive_seed(2051, family, difficulty)
    first = symbolic.generate(rng_for(seed), difficulty)
    second = word.generate(rng_for(seed), difficulty)
    assert first.problem_spec == second.problem_spec
    assert first.spec_hash == second.spec_hash
    assert first.structure_key == second.structure_key
    assert first.final_answer == second.final_answer
    assert first.solution_steps == second.solution_steps
    assert first.problem != second.problem


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
def test_l3_upgrade_batch2_g_steps_are_genuine(generator_id: str) -> None:
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    problem = generator.generate(rng_for(derive_seed(2052, seed_scope, 5)), 5)
    steps = {json.loads(step)["step"]: json.loads(step) for step in problem.solution_steps}
    answer = json.loads(problem.final_answer) if problem.answer_format == "json" else None

    if generator.structure_family == "msc52_convex_hull_area_family":
        assert steps["shoelace_area"]["twice_area"] == int(problem.final_answer)
        points = [tuple(point) for point in problem.problem_spec["inputs"]["points"]]
        hull = [tuple(vertex) for vertex in steps["hull_vertices"]["value"]]
        assert len(hull) >= 3
        assert set(hull) <= set(points)
        assert all(hull[index] != hull[(index + 1) % len(hull)] for index in range(len(hull)))
    else:
        assert answer is not None
        assert steps["transfer_function"]["laplace"] == answer["laplace"]
        assert steps["initial_conditions"]["solution"] == answer["solution"]
        assert steps["initial_conditions"]["y0"] == problem.problem_spec["inputs"]["y0"]


@pytest.mark.skipif(not BASELINE_PATH.exists(), reason="baseline snapshot unavailable")
def test_l3_upgrade_batch2_g_preserves_baseline_exactly() -> None:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assigner = SplitAssigner()
    checked = 0
    for generator_id in ALL_VARIANTS:
        generator = create_generator(generator_id)
        verifier = create_verifier(generator.verifier_id)
        for case in baseline[generator_id]:
            seed = derive_seed(
                778,
                generator_id,
                case["difficulty"] * 100 + case["index"],
            )
            problem = generator.generate(rng_for(seed), case["difficulty"])
            structure_hash = make_structure_hash(
                problem.structure_family or generator_id,
                problem.structure_key,
            )
            current = {
                "problem": problem.problem,
                "final_answer": problem.final_answer,
                "problem_spec": problem.problem_spec,
                "spec_hash": problem.spec_hash,
                "structure_key": problem.structure_key,
                "structure_family": problem.structure_family,
                "split": assigner.split_for(structure_hash),
            }
            for key, expected in case.items():
                if key not in {"difficulty", "index"}:
                    assert current[key] == expected
            result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
            assert result.passed, result.errors
            assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
            l2 = verifier.verify(problem, problem.final_answer)
            assert l2.passed, l2.errors
            assert l2.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC
            checked += 1
    assert checked == 120
