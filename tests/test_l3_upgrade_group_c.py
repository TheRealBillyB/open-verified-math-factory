from __future__ import annotations

import json
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

from mathfactory.models import VerificationLevel
from mathfactory.pipeline import _mutated_candidate
from mathfactory.registry import create_generator, create_verifier
from mathfactory.seeding import derive_seed, rng_for
from mathfactory.verifiers.polynomial_rings import _divmod_poly, _monic_gcd

BASELINE = Path(tempfile.gettempdir()) / "opencode" / "l3_upgrade_batch1_baseline.json"

FAMILY_VARIANTS = (
    "msc05_combinatorial_counting_v1",
    "msc05_combinatorial_counting_word_v1",
    "msc16_polynomial_ring_division_v1",
    "msc16_polynomial_ring_division_word_v1",
)
ERROR_VARIANTS = (
    "msc05_combinatorial_counting_error_detection_v1",
    "msc16_polynomial_ring_division_error_detection_v1",
)
INVERSE_VARIANT = "msc15_linear_system_inverse_v1"
ALL_VARIANTS = (*FAMILY_VARIANTS, *ERROR_VARIANTS, INVERSE_VARIANT)
FRAMING_PAIRS = (
    (
        "msc05_combinatorial_counting_v1",
        "msc05_combinatorial_counting_word_v1",
    ),
    (
        "msc16_polynomial_ring_division_v1",
        "msc16_polynomial_ring_division_word_v1",
    ),
)


def _generated(generator_id: str, difficulty: int, salt: int = 2040):
    generator = create_generator(generator_id)
    seed_scope = getattr(generator, "seed_scope", None) or generator_id
    seed = derive_seed(salt, seed_scope, difficulty)
    return generator, generator.generate(rng_for(seed), difficulty)


def _step_number(value: int | Fraction) -> int | str:
    fraction = value if isinstance(value, Fraction) else Fraction(value)
    if fraction.denominator == 1:
        return fraction.numerator
    return f"{fraction.numerator}/{fraction.denominator}"


def _expected_counting_intermediates(
    mode: str,
    values: dict[str, object],
) -> list[int]:
    if mode == "multinomial":
        total = values["total"]
        parts = values["parts"]
        assert isinstance(total, int) and isinstance(parts, list)
        denominator = math.prod(math.factorial(part) for part in parts)
        return [math.factorial(total), denominator, math.factorial(total) // denominator]
    if mode == "derangement":
        count = values["count"]
        forbidden = values["forbidden_positions"]
        assert isinstance(count, int) and isinstance(forbidden, list)
        valid = sum(
            (-1) ** fixed * math.comb(len(forbidden), fixed) * math.factorial(count - fixed)
            for fixed in range(len(forbidden) + 1)
        )
        return [
            len(forbidden) * math.factorial(count - 1),
            math.factorial(count) - valid,
            valid,
        ]
    limit = values["limit"]
    primes = values["primes"]
    assert isinstance(limit, int) and isinstance(primes, list)
    union = 0
    for mask in range(1, 1 << len(primes)):
        product = 1
        bits = 0
        for index, prime in enumerate(primes):
            if mask & (1 << index):
                product *= prime
                bits += 1
        term = limit // product
        union += term if bits % 2 else -term
    coprime = limit - union
    return [sum(limit // prime for prime in primes), union, coprime]


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_l3_contract_l2_fallback_and_mutations(
    generator_id: str,
    difficulty: int,
) -> None:
    generator, problem = _generated(generator_id, difficulty)
    verifier = create_verifier(generator.verifier_id)
    assert problem.solution_steps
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


@pytest.mark.parametrize("symbolic_id,word_id", FRAMING_PAIRS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_framing_parity_includes_steps(
    symbolic_id: str,
    word_id: str,
    difficulty: int,
) -> None:
    symbolic = create_generator(symbolic_id)
    word = create_generator(word_id)
    seed = derive_seed(2041, symbolic.seed_scope, difficulty)
    first = symbolic.generate(rng_for(seed), difficulty)
    second = word.generate(rng_for(seed), difficulty)
    assert first.problem_spec == second.problem_spec
    assert first.spec_hash == second.spec_hash
    assert first.structure_key == second.structure_key
    assert first.final_answer == second.final_answer
    assert first.solution_steps == second.solution_steps
    assert first.problem != second.problem


@pytest.mark.parametrize("generator_id", ERROR_VARIANTS)
@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_error_detection_steps_localize_and_correct(
    generator_id: str,
    difficulty: int,
) -> None:
    _, problem = _generated(generator_id, difficulty, salt=2042)
    answer = json.loads(problem.final_answer)
    spec = problem.problem_spec
    assert spec is not None
    derivation = spec["inputs"]["derivation"]
    steps = [json.loads(step) for step in problem.solution_steps]

    checks = [step for step in steps if step["step"] == "check_intermediate"]
    assert len(checks) == 3
    flawed = [step for step in checks if not step["matches"]]
    assert len(flawed) == 1
    flaw_step = flawed[0]
    assert flaw_step["index"] == answer["flawed_step"]
    assert flaw_step["observed"] == derivation[answer["flawed_step"]]["value"]
    assert flaw_step["expected"] == answer["corrected_value"]
    assert flaw_step["observed"] != flaw_step["expected"]
    for step in checks:
        if step["index"] != answer["flawed_step"]:
            assert step["matches"]

    diagnosis = next(step for step in steps if step["step"] == "identify_flaw")
    assert diagnosis["flawed_step"] == answer["flawed_step"]
    assert diagnosis["observed"] == flaw_step["observed"]
    assert diagnosis["corrected_value"] == answer["corrected_value"]

    corrected = next(step for step in steps if step["step"] == "verify_corrected_computation")
    assert corrected["corrected_values"][answer["flawed_step"]] == answer["corrected_value"]
    if generator_id.startswith("msc05"):
        base_values = {key: value for key, value in spec["inputs"].items() if key != "derivation"}
        expected = _expected_counting_intermediates(base_values["mode"], base_values)
    else:
        expected = [
            _divmod_poly(
                spec["inputs"]["dividend"],
                spec["inputs"]["divisor"],
                spec["inputs"]["prime"],
            )[0],
            _divmod_poly(
                spec["inputs"]["dividend"],
                spec["inputs"]["divisor"],
                spec["inputs"]["prime"],
            )[1],
            _monic_gcd(
                spec["inputs"]["dividend"],
                spec["inputs"]["divisor"],
                spec["inputs"]["prime"],
            ),
        ]
    assert corrected["corrected_values"] == expected


def _assert_inverse_steps(problem) -> None:
    spec = problem.problem_spec
    assert spec is not None
    inputs = spec["inputs"]
    answer = json.loads(problem.final_answer)["value"]
    solution = [Fraction(row[0]) for row in inputs["target_solution"]]
    size = len(inputs["A"])
    steps = {step["step"]: step for step in map(json.loads, problem.solution_steps)}

    assert set(steps) == {
        "substitute_target_solution",
        ("recover_matrix_entry" if inputs["mode"] == "matrix_entry" else "recover_rhs_entry"),
        "verify_target_solution",
    }
    substitution = steps["substitute_target_solution"]
    recovery = steps[
        "recover_matrix_entry" if inputs["mode"] == "matrix_entry" else "recover_rhs_entry"
    ]
    verification = steps["verify_target_solution"]
    row = inputs["row"]
    if inputs["mode"] == "matrix_entry":
        column = inputs["column"]
        matrix = [list(values) for values in inputs["A"]]
        matrix[row][column] = answer
        known_sum = sum(
            matrix[row][index] * solution[index] for index in range(size) if index != column
        )
        assert substitution["row"] == row
        assert substitution["missing_column"] == column
        assert substitution["known_sum"] == _step_number(known_sum)
        assert substitution["rhs"] == inputs["b"][row][0]
        assert recovery["row"] == row
        assert recovery["column"] == column
        assert recovery["numerator"] == _step_number(Fraction(inputs["b"][row][0]) - known_sum)
        assert recovery["denominator"] == _step_number(solution[column])
        assert recovery["value"] == answer
    else:
        recovered = sum(inputs["A"][row][index] * solution[index] for index in range(size))
        assert substitution["row"] == row
        assert substitution["recovered_rhs"] == _step_number(recovered)
        assert recovery["row"] == row
        assert recovery["value"] == answer
    assert verification["residuals"] == [0] * size


@pytest.mark.parametrize("difficulty", (1, 5, 10))
def test_inverse_steps_substitute_and_recover(difficulty: int) -> None:
    _, problem = _generated(INVERSE_VARIANT, difficulty, salt=2043)
    _assert_inverse_steps(problem)


def test_inverse_rhs_entry_steps_from_baseline() -> None:
    if not BASELINE.exists():
        pytest.skip("baseline snapshot is not available")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    generator = create_generator(INVERSE_VARIANT)
    rhs_cases = [
        case
        for case in baseline[INVERSE_VARIANT]
        if case["problem_spec"]["inputs"]["mode"] == "rhs_entry"
    ]
    assert rhs_cases
    for case in rhs_cases:
        difficulty = case["difficulty"]
        index = case["index"]
        seed = derive_seed(777, INVERSE_VARIANT, difficulty * 100 + index)
        problem = generator.generate(rng_for(seed), difficulty)
        assert problem.problem_spec["inputs"]["mode"] == "rhs_entry"
        _assert_inverse_steps(problem)


@pytest.mark.parametrize("generator_id", ALL_VARIANTS)
def test_baseline_cases_are_unchanged(generator_id: str) -> None:
    if not BASELINE.exists():
        pytest.skip("baseline snapshot is not available")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    generator = create_generator(generator_id)
    verifier = create_verifier(generator.verifier_id)
    for expected in baseline[generator_id]:
        difficulty = expected["difficulty"]
        index = expected["index"]
        seed = derive_seed(777, generator_id, difficulty * 100 + index)
        problem = generator.generate(rng_for(seed), difficulty)
        assert problem.problem == expected["problem"]
        assert problem.final_answer == expected["final_answer"]
        assert problem.problem_spec == expected["problem_spec"]
        assert problem.spec_hash == expected["spec_hash"]
        assert problem.structure_key == expected["structure_key"]
        assert problem.structure_family == expected["structure_family"]
        result = verifier.verify(problem, problem.final_answer, problem.solution_steps)
        assert result.passed, result.errors
        assert result.verification_level is VerificationLevel.L3_STEPS_SYMBOLIC
        l2 = verifier.verify(problem, problem.final_answer)
        assert l2.passed, l2.errors
        assert l2.verification_level is VerificationLevel.L2_ANSWER_SYMBOLIC
