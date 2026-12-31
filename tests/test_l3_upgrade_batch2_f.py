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
    "msc46_gram_schmidt_polynomial_family": (
        "msc46_gram_schmidt_polynomial_v1",
        "msc46_gram_schmidt_polynomial_word_v1",
    ),
    "msc47_rayleigh_quotient_family": (
        "msc47_rayleigh_quotient_v1",
        "msc47_rayleigh_quotient_word_v1",
    ),
    "msc49_euler_lagrange_extremal_family": (
        "msc49_euler_lagrange_extremal_v1",
        "msc49_euler_lagrange_extremal_word_v1",
    ),
}
VARIANTS = tuple(generator_id for pair in FAMILIES.values() for generator_id in pair)
BASELINE_PATH = Path(tempfile.gettempdir()) / "opencode" / "l3_upgrade_batch2_baseline.json"

EXPECTED_STEPS = {
    "msc46_gram_schmidt_polynomial_family": {
        "gram_schmidt_projections",
        "gram_schmidt_norms",
        "monic_orthogonal_polynomial",
    },
    "msc47_rayleigh_quotient_family": {
        "operator_action",
        "rayleigh_quotient",
        "variational_check",
        "eigenvector_check",
    },
    "msc49_euler_lagrange_extremal_family": {
        "euler_lagrange_derivative",
        "extremal_ansatz",
        "extremal_solution",
    },
}


@pytest.mark.parametrize("generator_id", VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_upgrade_batch2_f_contract(generator_id: str, difficulty: int) -> None:
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(2050, seed_scope, difficulty)
    problem = generator.generate(rng_for(seed), difficulty)
    assert problem.solution_steps
    step_names = {json.loads(step)["step"] for step in problem.solution_steps}
    assert EXPECTED_STEPS[generator.structure_family] <= step_names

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
def test_l3_upgrade_batch2_f_framing_parity(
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


@pytest.mark.skipif(not BASELINE_PATH.exists(), reason="baseline snapshot unavailable")
def test_l3_upgrade_batch2_f_preserves_baseline_exactly() -> None:
    baseline = json.loads(BASELINE_PATH.read_text())
    assigner = SplitAssigner()
    checked = 0
    for generator_id in VARIANTS:
        generator = create_generator(generator_id)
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
            checked += 1
    assert checked == 180
