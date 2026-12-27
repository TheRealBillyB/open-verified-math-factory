from __future__ import annotations

import sympy as sp

from mathfactory.dedup import (
    DedupGate,
    SplitAssigner,
    assert_split_isolation,
    canonical_sympy_structure,
    exact_problem_hash,
    hamming_distance,
    make_structure_hash,
    simhash64,
)


def test_exact_duplicate_is_rejected() -> None:
    gate = DedupGate()
    structure = make_structure_hash("g", "same")
    first = gate.check_and_add(
        problem_text="Compute 2 + 2.",
        structure_hash=structure,
        framing_type="symbolic",
    )
    second = gate.check_and_add(
        problem_text="  Compute   2 + 2. ",
        structure_hash=structure,
        framing_type="word_problem",
    )
    assert first.accepted
    assert not second.accepted
    assert second.reason == "exact_duplicate"


def test_framing_cap_and_distinct_framing_rule() -> None:
    gate = DedupGate(framing_cap=2, distinct_framings_only=False)
    structure = make_structure_hash("g", "structure")
    first = gate.check_and_add(
        problem_text="alpha beta gamma delta epsilon zeta eta theta",
        structure_hash=structure,
        framing_type="symbolic",
    )
    second = gate.check_and_add(
        problem_text="one two three four five six seven eight nine ten",
        structure_hash=structure,
        framing_type="symbolic",
    )
    third = gate.check_and_add(
        problem_text="completely different words for another mathematical framing",
        structure_hash=structure,
        framing_type="inverse",
    )
    assert first.accepted
    assert second.accepted
    assert not third.accepted
    assert third.reason == "framing_cap_reached"

    strict = DedupGate()
    strict.check_and_add(
        problem_text="first framing with unique wording",
        structure_hash=structure,
        framing_type="symbolic",
    )
    repeated = strict.check_and_add(
        problem_text="second framing with other wording entirely",
        structure_hash=structure,
        framing_type="symbolic",
    )
    assert not repeated.accepted
    assert repeated.reason == "framing_type_already_used"


def test_split_assignment_is_stable_and_isolated() -> None:
    assigner = SplitAssigner(test_fraction=0.2, seed=7)
    structure = make_structure_hash("g", "structure")
    assert assigner.split_for(structure) == assigner.split_for(structure)

    gate = DedupGate(split_assigner=assigner)
    decision = gate.check_and_add(
        problem_text="unique problem text",
        structure_hash=structure,
        framing_type="symbolic",
    )
    assert decision.split == assigner.split_for(structure)
    gate.assert_split_isolation()
    assert_split_isolation(
        [
            {"structure_hash": structure, "split": decision.split},
        ]
    )


def test_canonical_sympy_structure_preserves_exponents() -> None:
    x, y = sp.symbols("x y")
    assert canonical_sympy_structure(x**3) != canonical_sympy_structure(x**5)
    assert canonical_sympy_structure(x**3 + x) != canonical_sympy_structure(x**5 + x)
    assert canonical_sympy_structure(x ** sp.Rational(1, 3)) != canonical_sympy_structure(
        x ** sp.Rational(1, 5)
    )
    assert canonical_sympy_structure(x ** sp.Rational(3, 2)) != canonical_sympy_structure(
        x ** sp.Rational(5, 2)
    )
    assert canonical_sympy_structure(x**3 + 5 * x) == canonical_sympy_structure(y**3 + 9 * y)


def test_near_duplicate_gate_allows_distinct_structures() -> None:
    first_text = (
        "How many 4-element subsets can be chosen from a set with 6 elements? "
        "Return an exact integer."
    )
    second_text = (
        "How many 4-element subsets can be chosen from a set with 11 elements? "
        "Return an exact integer."
    )
    assert hamming_distance(simhash64(first_text), simhash64(second_text)) <= 3

    gate = DedupGate()
    first = gate.check_and_add(
        problem_text=first_text,
        structure_hash=make_structure_hash("g", "combinations:n=6:k=4"),
        framing_type="symbolic",
    )
    second = gate.check_and_add(
        problem_text=second_text,
        structure_hash=make_structure_hash("g", "combinations:n=11:k=4"),
        framing_type="symbolic",
    )
    assert first.accepted
    assert second.accepted


def test_near_duplicate_gate_rejects_reworded_same_structure() -> None:
    gate = DedupGate(distinct_framings_only=False)
    structure = make_structure_hash("g", "same-structure")
    base = " ".join(f"token{index}" for index in range(100))
    first = gate.check_and_add(
        problem_text=base,
        structure_hash=structure,
        framing_type="symbolic",
    )
    second = gate.check_and_add(
        problem_text=base + " extra",
        structure_hash=structure,
        framing_type="symbolic",
    )
    assert first.accepted
    assert not second.accepted
    assert second.reason == "near_duplicate"


def test_canonical_constant_placeholders_follow_structure_not_numeric_order() -> None:
    x = sp.symbols("x")
    assert canonical_sympy_structure(3 * x**2 + 5 * x) == canonical_sympy_structure(
        5 * x**2 + 3 * x
    )
    assert canonical_sympy_structure(3 * x**3 + 7 * x + 11) == canonical_sympy_structure(
        11 * x**3 + 3 * x + 7
    )
    assert canonical_sympy_structure(3 * x**2 + 5 * x) != canonical_sympy_structure(
        3 * x**2 + 5 * x + 7
    )


def test_canonical_structure_preserves_noncommutative_argument_order() -> None:
    x = sp.symbols("x")
    assert canonical_sympy_structure(sp.Mod(x, 5)) != canonical_sympy_structure(sp.Mod(5, x))
    assert canonical_sympy_structure(sp.Lt(x, 5)) != canonical_sympy_structure(sp.Lt(5, x))


def test_canonical_sympy_structure_alpha_renames_and_abstracts_constants() -> None:
    x, y = sp.symbols("x y")
    assert canonical_sympy_structure(x**2 + 3 * x) == canonical_sympy_structure(y**2 + 3 * y)
    assert canonical_sympy_structure(5 * x + 1) == canonical_sympy_structure(9 * y + 1)
    assert exact_problem_hash(" A  B ") == exact_problem_hash("a b")
