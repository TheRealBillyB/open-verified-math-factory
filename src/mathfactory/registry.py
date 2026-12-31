"""Plugin registry. Generators and verifiers are registered separately."""

from __future__ import annotations

import importlib
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, TypeVar

from .models import RawProblem, VerificationResult


class ProblemGenerator(Protocol):
    generator_id: str
    verifier_id: str
    msc_codes: tuple[str, ...]
    difficulty_range: tuple[int, int]

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        """Generate one problem from a caller-supplied deterministic RNG."""


class Verifier(Protocol):
    verifier_id: str

    def verify(
        self,
        problem: RawProblem,
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        """Independently check a candidate answer and optional derivation steps."""


class SpecVerifier(Protocol):
    verifier_id: str
    supported_spec_versions: tuple[int, ...]

    def verify_spec(
        self,
        spec: Mapping[str, Any],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        """Verify a candidate from a canonical machine-readable problem spec."""


GeneratorT = TypeVar("GeneratorT", bound=ProblemGenerator)
VerifierT = TypeVar("VerifierT", bound=Verifier)

_GENERATORS: dict[str, Callable[[], ProblemGenerator]] = {}
_VERIFIERS: dict[str, Callable[[], Verifier]] = {}
_BUILTINS_LOADED = False


def register_generator(cls: type[GeneratorT]) -> type[GeneratorT]:
    generator_id = getattr(cls, "generator_id", None)
    if not generator_id:
        raise ValueError("generator class must define generator_id")
    if generator_id in _GENERATORS:
        raise ValueError(f"duplicate generator_id: {generator_id}")
    _GENERATORS[generator_id] = cls
    return cls


def register_verifier(cls: type[VerifierT]) -> type[VerifierT]:
    verifier_id = getattr(cls, "verifier_id", None)
    if not verifier_id:
        raise ValueError("verifier class must define verifier_id")
    if verifier_id in _VERIFIERS:
        raise ValueError(f"duplicate verifier_id: {verifier_id}")
    _VERIFIERS[verifier_id] = cls
    return cls


def create_generator(generator_id: str) -> ProblemGenerator:
    load_builtin_plugins()
    try:
        return _GENERATORS[generator_id]()
    except KeyError as exc:
        raise KeyError(f"unknown generator: {generator_id}") from exc


def create_verifier(verifier_id: str) -> Verifier:
    load_builtin_plugins()
    try:
        return _VERIFIERS[verifier_id]()
    except KeyError as exc:
        raise KeyError(f"unknown verifier: {verifier_id}") from exc


def generator_ids() -> tuple[str, ...]:
    load_builtin_plugins()
    return tuple(sorted(_GENERATORS))


def verifier_ids() -> tuple[str, ...]:
    load_builtin_plugins()
    return tuple(sorted(_VERIFIERS))


def load_builtin_plugins() -> None:
    """Import built-in plugins once per process, including worker processes."""

    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    for module_name in (
        "mathfactory.verifiers.linear_algebra",
        "mathfactory.verifiers.combinatorics",
        "mathfactory.verifiers.calculus",
        "mathfactory.verifiers.logic_sat",
        "mathfactory.verifiers.number_theory",
        "mathfactory.verifiers.polynomials",
        "mathfactory.verifiers.ode",
        "mathfactory.verifiers.probability",
        "mathfactory.verifiers.optimization",
        "mathfactory.verifiers.bridges",
        "mathfactory.verifiers.order_lattices",
        "mathfactory.verifiers.group_theory",
        "mathfactory.verifiers.pde",
        "mathfactory.verifiers.geometry",
        "mathfactory.verifiers.game_theory",
        "mathfactory.verifiers.coding_theory",
        "mathfactory.verifiers.bridges_batch2",
        "mathfactory.verifiers.field_theory",
        "mathfactory.verifiers.ring_theory",
        "mathfactory.verifiers.measure",
        "mathfactory.verifiers.complex_analysis",
        "mathfactory.verifiers.series",
        "mathfactory.verifiers.convex_geometry",
        "mathfactory.verifiers.differential_geometry",
        "mathfactory.verifiers.topology",
        "mathfactory.verifiers.algebraic_topology",
        "mathfactory.verifiers.numerical",
        "mathfactory.verifiers.bridges_batch3",
        "mathfactory.verifiers.algebraic_geometry",
        "mathfactory.verifiers.homological_algebra",
        "mathfactory.verifiers.special_functions",
        "mathfactory.verifiers.dynamical_systems",
        "mathfactory.verifiers.integral_equations",
        "mathfactory.verifiers.functional_analysis",
        "mathfactory.verifiers.operator_theory",
        "mathfactory.verifiers.calculus_variations",
        "mathfactory.verifiers.theoretical_cs",
        "mathfactory.verifiers.mechanics",
        "mathfactory.verifiers.bridges_wave2_batch1",
        "mathfactory.verifiers.universal_algebra",
        "mathfactory.verifiers.lie_algebras",
        "mathfactory.verifiers.difference_equations",
        "mathfactory.verifiers.integral_transforms",
        "mathfactory.verifiers.continuum_mechanics",
        "mathfactory.verifiers.fluid_mechanics",
        "mathfactory.verifiers.optics_em",
        "mathfactory.verifiers.heat_transfer",
        "mathfactory.verifiers.quantum_theory",
        "mathfactory.verifiers.relativity",
        "mathfactory.verifiers.bridges_wave2_batch2",
        "mathfactory.verifiers.combinatorics_counting",
        "mathfactory.verifiers.mathematical_biology",
        "mathfactory.verifiers.polynomial_rings",
        "mathfactory.verifiers.simplicial_topology",
        "mathfactory.verifiers.linear_codes",
        "mathfactory.verifiers.framing_variants",
        "mathfactory.verifiers.k_theory",
        "mathfactory.verifiers.lie_groups",
        "mathfactory.verifiers.potential_theory",
        "mathfactory.verifiers.several_complex_variables",
        "mathfactory.verifiers.approximations",
        "mathfactory.verifiers.harmonic_analysis",
        "mathfactory.verifiers.manifolds",
        "mathfactory.verifiers.exterior_forms",
        "mathfactory.verifiers.statistical_mechanics",
        "mathfactory.verifiers.celestial_mechanics",
        "mathfactory.verifiers.geophysics",
        "mathfactory.verifiers.bridges_wave2_batch4",
        "mathfactory.verifiers.number_theory_depth",
        "mathfactory.verifiers.linear_algebra_depth",
        "mathfactory.verifiers.calculus_depth",
        "mathfactory.verifiers.probability_depth",
        "mathfactory.verifiers.statistics_depth",
        "mathfactory.verifiers.combinatorics_depth2",
        "mathfactory.verifiers.number_theory_depth2",
        "mathfactory.verifiers.commutative_special_depth2",
        "mathfactory.verifiers.finite_groups_depth2",
        "mathfactory.verifiers.analysis_depth2",
        "mathfactory.verifiers.geometry_probability_depth2",
        "mathfactory.verifiers.numerical_depth2",
        "mathfactory.verifiers.network_flow_depth2",
        "mathfactory.verifiers.logic_lattice_depth3",
        "mathfactory.verifiers.number_theory_fields_depth3",
        "mathfactory.verifiers.algebraic_representation_depth3",
        "mathfactory.verifiers.analysis_geometry_depth3",
        "mathfactory.verifiers.transforms_geometry_depth3",
        "mathfactory.verifiers.stats_numeric_depth3",
        "mathfactory.verifiers.relations_combinatorics_depth4",
        "mathfactory.verifiers.quadratic_rings_depth4",
        "mathfactory.verifiers.groups_voting_depth4",
        "mathfactory.verifiers.analysis_functional_depth4",
        "mathfactory.verifiers.probability_control_depth4",
        "mathfactory.verifiers.logic_categories_depth5",
        "mathfactory.verifiers.forms_ideals_depth5",
        "mathfactory.verifiers.groups_inequalities_geometry_depth5",
        "mathfactory.verifiers.dynamics_pde_depth5",
        "mathfactory.verifiers.applications_algorithms_depth5",
        "mathfactory.verifiers.number_polynomials_depth6",
        "mathfactory.verifiers.affine_measure_delay_depth6",
        "mathfactory.verifiers.series_operators_depth6",
        "mathfactory.verifiers.projective_metric_elliptic_depth6",
        "mathfactory.verifiers.taylor_hamiltonian_depth6",
        "mathfactory.generators.linear_algebra",
        "mathfactory.generators.combinatorics",
        "mathfactory.generators.calculus",
        "mathfactory.generators.logic_sat",
        "mathfactory.generators.number_theory",
        "mathfactory.generators.polynomials",
        "mathfactory.generators.ode",
        "mathfactory.generators.probability",
        "mathfactory.generators.optimization",
        "mathfactory.generators.bridges",
        "mathfactory.generators.order_lattices",
        "mathfactory.generators.group_theory",
        "mathfactory.generators.pde",
        "mathfactory.generators.geometry",
        "mathfactory.generators.game_theory",
        "mathfactory.generators.coding_theory",
        "mathfactory.generators.bridges_batch2",
        "mathfactory.generators.field_theory",
        "mathfactory.generators.ring_theory",
        "mathfactory.generators.measure",
        "mathfactory.generators.complex_analysis",
        "mathfactory.generators.series",
        "mathfactory.generators.convex_geometry",
        "mathfactory.generators.differential_geometry",
        "mathfactory.generators.topology",
        "mathfactory.generators.algebraic_topology",
        "mathfactory.generators.numerical",
        "mathfactory.generators.bridges_batch3",
        "mathfactory.generators.algebraic_geometry",
        "mathfactory.generators.homological_algebra",
        "mathfactory.generators.special_functions",
        "mathfactory.generators.dynamical_systems",
        "mathfactory.generators.integral_equations",
        "mathfactory.generators.functional_analysis",
        "mathfactory.generators.operator_theory",
        "mathfactory.generators.calculus_variations",
        "mathfactory.generators.theoretical_cs",
        "mathfactory.generators.mechanics",
        "mathfactory.generators.bridges_wave2_batch1",
        "mathfactory.generators.universal_algebra",
        "mathfactory.generators.lie_algebras",
        "mathfactory.generators.difference_equations",
        "mathfactory.generators.integral_transforms",
        "mathfactory.generators.continuum_mechanics",
        "mathfactory.generators.fluid_mechanics",
        "mathfactory.generators.optics_em",
        "mathfactory.generators.heat_transfer",
        "mathfactory.generators.quantum_theory",
        "mathfactory.generators.relativity",
        "mathfactory.generators.bridges_wave2_batch2",
        "mathfactory.generators.combinatorics_counting",
        "mathfactory.generators.mathematical_biology",
        "mathfactory.generators.polynomial_rings",
        "mathfactory.generators.simplicial_topology",
        "mathfactory.generators.linear_codes",
        "mathfactory.generators.framing_variants",
        "mathfactory.generators.k_theory",
        "mathfactory.generators.lie_groups",
        "mathfactory.generators.potential_theory",
        "mathfactory.generators.several_complex_variables",
        "mathfactory.generators.approximations",
        "mathfactory.generators.harmonic_analysis",
        "mathfactory.generators.manifolds",
        "mathfactory.generators.exterior_forms",
        "mathfactory.generators.statistical_mechanics",
        "mathfactory.generators.celestial_mechanics",
        "mathfactory.generators.geophysics",
        "mathfactory.generators.bridges_wave2_batch4",
        "mathfactory.generators.number_theory_depth",
        "mathfactory.generators.linear_algebra_depth",
        "mathfactory.generators.calculus_depth",
        "mathfactory.generators.probability_depth",
        "mathfactory.generators.statistics_depth",
        "mathfactory.generators.combinatorics_depth2",
        "mathfactory.generators.number_theory_depth2",
        "mathfactory.generators.commutative_special_depth2",
        "mathfactory.generators.finite_groups_depth2",
        "mathfactory.generators.analysis_depth2",
        "mathfactory.generators.geometry_probability_depth2",
        "mathfactory.generators.numerical_depth2",
        "mathfactory.generators.network_flow_depth2",
        "mathfactory.generators.logic_lattice_depth3",
        "mathfactory.generators.number_theory_fields_depth3",
        "mathfactory.generators.algebraic_representation_depth3",
        "mathfactory.generators.analysis_geometry_depth3",
        "mathfactory.generators.transforms_geometry_depth3",
        "mathfactory.generators.stats_numeric_depth3",
        "mathfactory.generators.relations_combinatorics_depth4",
        "mathfactory.generators.quadratic_rings_depth4",
        "mathfactory.generators.groups_voting_depth4",
        "mathfactory.generators.analysis_functional_depth4",
        "mathfactory.generators.probability_control_depth4",
        "mathfactory.generators.logic_categories_depth5",
        "mathfactory.generators.forms_ideals_depth5",
        "mathfactory.generators.groups_inequalities_geometry_depth5",
        "mathfactory.generators.dynamics_pde_depth5",
        "mathfactory.generators.applications_algorithms_depth5",
        "mathfactory.generators.number_polynomials_depth6",
        "mathfactory.generators.affine_measure_delay_depth6",
        "mathfactory.generators.series_operators_depth6",
        "mathfactory.generators.projective_metric_elliptic_depth6",
        "mathfactory.generators.taylor_hamiltonian_depth6",
    ):
        importlib.import_module(module_name)
    _BUILTINS_LOADED = True
