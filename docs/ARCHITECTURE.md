# Technical Architecture

## 1. High-Level Pipeline ("The Factory")

The system separates **mathematical truth generation** (fast, deterministic, CPU-bound, \$0/row) from **natural-language framing & reasoning enrichment** (optional, GPU/LLM-bound, selectively applied).

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                     TIER 1: PURE CPU FACTORY ($0/row)                    │
│                                                                          │
│  [MSC2020 Branch Generators]  ──(seed, difficulty, params)──▶ Raw Problem│
│   (Algebra, Analysis, ODEs,                                     + Target │
│    Linear Alg, Prob, Z3, ...)                                            │
│             │                                                            │
│             ▼                                                            │
│  [Independent Code Verifier]  ──(SymPy / Z3 / Lean 4 / Exact)──▶ FAIL ✕  │
│   • Verifies problem well-posedness (unique/valid solution)              │
│   • Verifies final answer                                                │
│   • Verifies intermediate derivation steps (where supported)             │
│             │ PASS ✓                                                     │
│             ▼                                                            │
│  [Canonicalizer & Dedup Gate]                                            │
│   • Exact & near-duplicate text check                                    │
│   • Canonical symbolic AST hash (var-normalized)                         │
│   • Per-structure framing cap (max 3–5 distinct framings)                │
│   • Strict train/test structural-hash isolation                          │
│             │ PASS ✓                                                     │
│             ▼                                                            │
│  [Saturation & Quality Tracker] ──▶ Updates branch yield & stops early   │
│             │                       when novelty curve flattens          │
│             ▼                                                            │
│  [Partitioned ZSTD Parquet Store] (Tier 1 Massive Verified Archive)      │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │ (Sampled diverse / high-value slice)
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│              TIER 2: OPTIONAL NL / CoT ENRICHMENT (Local GPU / API)      │
│                                                                          │
│  [Open-Weight LLM Rewriter]                                              │
│   • Converts raw symbolic specs into varied word problems,               │
│     "spot the flaw" tasks, and natural step-by-step explanations         │
│             │                                                            │
│             ▼                                                            │
│  [Mandatory Re-Verification Gate]                                        │
│   • Parses final answer & intermediate equations from LLM output         │
│   • Re-checks against the exact Tier 1 verifier                          │
│   • Drops any trace with wrong answer or invalid intermediate step       │
│             │ PASS ✓                                                     │
│             ▼                                                            │
│  [Tier 2 Enriched Parquet Slice] (SFT / Natural-Language Reasoning)      │
└──────────────────────────────────────────────────────────────────────────┘
```

### Why Two Tiers?
- **Throughput reality:** A 24-core CPU can generate and code-verify **10M–30M+** Tier 1 symbolic problems + deterministic structured derivations in days/weeks. Running a local LLM on a single 16 GB GPU at ~50–100 tok/s across 10M × 500-token explanations would take years.
- **Maximum community value:** Tier 1 gives labs a massive, zero-error, RLVR-ready and symbolic archive spanning all of mathematics; Tier 2 adds a curated 500k–2M rich natural-language & chain-of-thought subset on top without bottlenecking Tier 1.

---

## 2. Taxonomy: MSC2020 Backbone

Rather than inventing an ad-hoc topic list, every generator and problem is indexed using the **Mathematics Subject Classification (MSC2020)**:
- **63 top-level 2-digit classes** (e.g., `03` Mathematical logic, `05` Combinatorics, `11` Number theory, `15` Linear & multilinear algebra, `26` Real functions, `34` Ordinary differential equations, `60` Probability theory, `65` Numerical analysis, `90` Operations research / optimization, `91` Game theory, etc.).
- **Hundreds of 3-character sub-branches** (e.g., `11A`, `15A`, `34A`, `60J`).
- **Leaf 5-character codes** where applicable (e.g., `11A07` Congruences, `60J10` Markov chains).

**Cross-Branch "Bridge" Problems:**
Problems that intentionally compose techniques from 2–4 distinct branches carry **all** participating MSC2020 codes in `msc_codes: list[str]` and `is_cross_branch: true`. Examples:
- Linear Algebra (`15`) + Differential Equations (`34`): coupled linear ODE systems via eigendecomposition / matrix exponentials.
- Graph Theory (`05`) + Probability (`60`): hitting times and stationary distributions of random walks on structured graphs.
- Multivariable Calculus (`26`) + Optimization (`90`): constrained KKT / Lagrange multiplier problems verified symbolically.
- Modular Arithmetic (`11`) + Linear Algebra (`15`): matrices and recurrences over finite fields $\mathbb{F}_p$.

---

## 3. Generator & Verifier Plugin Contract

### Design Principle: Independent Verification (Never "Grade Your Own Homework")
A generator may construct a problem **backwards** from a known target (e.g., start with a closed-form expression $F(x)$, differentiate it to produce an integration problem $\int f(x)\,dx$, or construct a matrix from known eigenvalues/eigenvectors).

However, the **verifier** must check the generated problem independently:
1. **Well-posedness check:** Confirm no division by zero, domain violation, degenerate edge case, or unintended ambiguity (e.g., checking a linear system actually has full rank when a unique solution is claimed).
2. **Answer verification:** Independently verify the solution satisfies the problem statement (symbolic equivalence `simplify(lhs - rhs) == 0`, exact rational/arbitrary-precision checks, Z3 satisfiability/unsatisfiability proofs, or Lean 4 tactic checking).
3. **Step verification (when producing derivations):** Check intermediate transitions—e.g. algebraic equivalence between consecutive lines, valid rule applications, or exact intermediate checkpoint values.

### Verification Levels (Tagged per Row)
Every record declares its exact verification rigor so trainers can filter by strictness:
- `L1_ANSWER_NUMERIC`: Verified via high-precision numerical / randomized multi-point evaluation (fallback only when symbolic verification is undecidable; must include strict tolerance and multi-point testing).
- `L2_ANSWER_SYMBOLIC`: Final answer proven exact via symbolic CAS (SymPy, SageMath, exact rational/integer arithmetic) or SMT (Z3).
- `L3_STEPS_SYMBOLIC`: Both final answer **and** every intermediate derivation step independently checked via CAS/SMT.
- `L4_FORMAL_PROOF`: Fully machine-checked formal proof (e.g., Lean 4 kernel verified).

### Recommended Tech Stack
- **Orchestration & Generators:** Python 3.11+ (with `multiprocessing` / worker pool tuned to 24 cores; optional Rust extensions via PyO3 if any generator or canonicalizer becomes CPU-bound).
- **Symbolic & Exact Math:** `sympy`, `mpmath`, `gmpy2`, `fractions`, `numpy`/`scipy` (strictly for numeric cross-checks, never unverified float equality).
- **Logic, Constraints & Discrete Math:** `z3-solver`, `networkx`, `python-sat`.
- **Formal Proofs (selected branches):** Lean 4 (via subprocess/server pool) for proof-heavy branches like abstract algebra, real analysis, logic, and topology.
- **Storage & Dedup:** SQLite/LMDB/RocksDB (or DuckDB) for fast local deduplication & metadata indexing; `pyarrow` for ZSTD-compressed Parquet shards.

### Generator and Verifier Interfaces (Implemented Contract)

Generation and verification are registered separately so a generator cannot
silently grade its own homework:

```python
class ProblemGenerator(Protocol):
    generator_id: str          # e.g. "msc34_coupled_linear_ode_v1"
    verifier_id: str           # independently registered verifier
    msc_codes: tuple[str, ...] # e.g. ("34A30", "15A18")
    difficulty_range: tuple[int, int]

    def generate(self, rng: random.Random, difficulty: int) -> RawProblem:
        ...


class Verifier(Protocol):
    verifier_id: str           # exact module + version

    def verify(
        self,
        problem: RawProblem,
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        ...
```

Keeping `verify()` as a pure, stateless function lets the same verifier act as:
1. The **ingestion gate** while building the dataset, and
2. The **standalone RLVR grader** published alongside the dataset on Hugging Face.

A passing `VerificationResult` is bound to the exact problem text, supplied
solution steps, and candidate-answer string by SHA-256. The Parquet writer rejects a result from a different verifier or a
result that certifies a different problem, steps, or answer than those stored in
the row.

For Wave 1 multi-framing and Tier 2 enrichment, the proposed contract is
spec-first: the verifier consumes a canonical machine-readable `problem_spec`
and prose is a presentation layer. See
[FRAMING_AND_VERIFICATION.md](FRAMING_AND_VERIFICATION.md). The Phase 0
prose-parsing verifiers remain legacy compatibility paths.

---

## 4. Deduplication, Controlled Variation & Anti-Leakage

### Why Pure Deduplication Isn't Enough
- **Bad duplication:** 5,000 copies of `ax + b = c` with swapped integers or nouns wastes compute and causes template memorization.
- **Good variation:** 3–5 genuinely distinct framings of the same underlying mathematical structure (pure symbolic, word problem, inverse/missing-constraint framing, "spot the flaw in this student's proof") teaches **surface invariance** ("apples vs. oranges").

### Three-Layer Gate
1. **Exact & Near-Duplicate Text Gate:**
   - Normalized SHA-256 hash of problem text (zero exact duplicates allowed).
   - MinHash / SimHash near-duplicate check within each branch to block trivially reworded copies. The implemented Phase 0 gate uses SimHash only within the same `structure_hash`; distinct structures are not rejected solely because short template text looks similar.
2. **Canonical Structural AST Hash:**
   - Parse the core mathematical statement into a canonical form: alpha-rename bound/free variables (`x, y, t -> v0, v1, v2`), normalize commutative term ordering, and optionally abstract literal constants into structural type slots (keeping small special constants like `0, 1, -1, 2` intact). Integer exponent values are preserved so `x**3` and `x**5` remain distinct.
   - Store `structure_hash` on every row.
   - Enforce a **configurable framing cap** per `structure_hash` (default: **max 3–5 rows**, requiring each row sharing a `structure_hash` to have a distinct `framing_type` such as `symbolic`, `word_problem`, `inverse`, `error_detection`, or `proof`).
3. **Strict Train / Test Isolation:**
   - Split assignment (`train` vs. `test`) is determined by `structure_hash` (not individual row ID).
   - **Rule:** If a `structure_hash` is assigned to `test`, *zero* variants of that structure may appear in `train`. This guarantees an uncontaminated evaluation split.
   - **Dataset-wide policy:** Phase 0 uses `split_policy_version=v1`, a fixed seed independent of the generation master seed, and `test_fraction=0.05`. Changing the policy requires a new dataset version. Exported shards are checked individually and can be checked together with `mathfactory check-splits`.

---

## 5. Diminishing-Returns & Saturation Detection

Instead of forcing an arbitrary fixed count (e.g., 10,000) on every branch, each branch uses **soft caps during breadth-first waves** and **automatic saturation stopping** during depth waves:

1. **Novelty Yield Metric:**
   - Measure over sliding windows of $N = 1,000$ generated attempts (not only accepted/verified rows):
     - `unique_structure_rate`: fraction producing a previously unseen `structure_hash`.
     - `technique_combo_gain`: new combinations of `(msc_codes, solver_rules_used, difficulty_tier)`.
   - When `unique_structure_rate` drops below a threshold (e.g., `< 15%`) across two consecutive windows, flag that generator as **saturated** and stop scheduling it at the next deterministic batch boundary until new compositional rules or harder templates are added.
   - Fixed batch boundaries make stop decisions independent of worker count.
2. **Difficulty Calibration & Easy-Tier Cap:**
   - Tag every problem with an estimated `difficulty` (`1` = elementary through `10` = research/olympiad/graduate).
   - Periodically benchmark a small sample (e.g., 200 problems per branch/tier) against a fast local baseline model (7B–8B).
   - Cap easy tiers where the baseline already exceeds ~95% accuracy at a modest foundational share (e.g., 10–15% of the branch) and allocate the bulk of volume to the medium/hard bands where models actually learn.

---

## 6. Dataset Schema & Hugging Face Layout

### Parquet Row Schema
| Column | Type | Description |
|---|---|---|
| `id` | `string` | Globally unique deterministic ID (UUIDv5 or content hash) |
| `split` | `string` | `"train"` or `"test"` (strictly separated by `structure_hash`) |
| `tier` | `string` | `"tier1_symbolic"` or `"tier2_enriched"` |
| `msc_primary` | `string` | Primary 2-digit or 5-char MSC2020 code (e.g., `"34A30"`) |
| `msc_codes` | `list<string>` | All MSC2020 codes involved (multiple for cross-branch problems) |
| `branch_name` | `string` | Human-readable branch name (e.g., `"ordinary_differential_equations"`) |
| `is_cross_branch` | `bool` | Whether problem composes 2+ distinct top-level MSC2020 branches |
| `difficulty` | `int8` | Calibrated difficulty tier (`1`–`10`) |
| `framing_type` | `string` | `"symbolic"`, `"word_problem"`, `"proof"`, `"inverse"`, `"error_detection"` |
| `problem` | `string` | The problem statement (clean LaTeX + plain text) |
| `problem_spec` | `string?` | Canonical JSON machine-readable specification, or null for legacy rows |
| `spec_hash` | `string?` | SHA-256 of canonical `problem_spec`, or null for legacy rows |
| `solution_steps` | `list<string>` | Ordered, verified derivation steps (structured or natural language) |
| `final_answer` | `string` | Canonical machine-checkable final answer |
| `answer_format` | `string` | Expected parser format (`"sympy_expr"`, `"exact_int"`, `"exact_rational"`, `"set"`, `"matrix"`, `"lean4_proof"`, etc.) |
| `verification_level` | `string` | `"L1_ANSWER_NUMERIC"`, `"L2_ANSWER_SYMBOLIC"`, `"L3_STEPS_SYMBOLIC"`, or `"L4_FORMAL_PROOF"` |
| `verifier_id` | `string` | Exact verifier module + version that certified this row |
| `generator_id` | `string` | Generator module + version |
| `seed` | `int64` | Deterministic RNG seed for full reproducibility |
| `structure_hash` | `string` | Canonical AST fingerprint for dedup & framing balance |
| `provenance` | `string` | `"programmatic_only"` or model ID + license used for Tier 2 phrasing |

Schema version `2.0.0` adds the optional `problem_spec` and `spec_hash` columns.
Legacy rows use null for both.

`structure_hash` is computed from the generator's `structure_family` and canonical
structure projection. Framings that must share caps and train/test assignment
must share both `structure_family` and `seed_scope`; `generator_id` alone is not
the structural namespace.

### Hugging Face Repository Structure
Designed to work cleanly at 500k rows **and** scale smoothly to 10M–30M+ rows (~20–60 GB ZSTD Parquet):
- **Per-branch subsets (configs):** e.g., `load_dataset("<repo>", "linear_algebra")`, `load_dataset("<repo>", "cross_branch")`, so users can stream or download only what they need.
- **`balanced_core` subset:** A curated, evenly balanced ~500k–1M slice spanning all active branches and difficulty bands—the default entry point for indie open-source trainers.
- **`full` subset:** The complete archive across all waves.
- **`verifiers/` package (bundled in repo or companion GitHub repo):** Lightweight, zero-bloat Python package exposing `verify_answer(row, candidate, steps=None)` so any lab can plug the dataset straight into an RLVR training loop. Answer-only calls produce L2; supplying candidate steps enables L3 grading.
- **Dataset Card (`README.md` on HF):** Full statistics table (rows per MSC2020 branch, difficulty distribution, verification-level breakdown, contamination checks, and license).

---

## 7. Quality Audit Checklist (Before Any Public Release)
1. **Zero-error spot audit:** Re-run the standalone verifier suite over 100% of `test` and a random sample of `train` in a clean environment—require **0.00% verifier failures**.
2. **Leakage check:** Assert `set(train.structure_hash).isdisjoint(set(test.structure_hash))` and check against common public eval benchmarks (GSM8K, MATH-500, AIME) to avoid accidental benchmark contamination.
3. **Human sanity check:** Manually inspect 50 random rows per new generator to catch subtle wording bugs, ugly LaTeX, or mathematically trivial degeneracies that still technically pass a verifier.
4. **Proof-of-concept validation (when budget permits):** Run a low-cost LoRA/QLoRA fine-tune on a small 1.5B–3B open model (a few dollars on RunPod) and publish before/after scores on both the held-out `test` split and standard public benchmarks.
