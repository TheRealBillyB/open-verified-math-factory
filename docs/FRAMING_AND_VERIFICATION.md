# Framing-Independent Verification Design

**Status:** Implemented for the linear-system pilot; required for Wave 1 expansion
**Scope:** Multi-framing Tier 1 generation and Tier 2 natural-language enrichment

## Implementation Status

The linear-system pilot now has a canonical spec and two registered framings:

- `msc15_linear_system_v1` (`symbolic`)
- `msc15_linear_system_word_v1` (`word_problem`)

For the same seed, both produce the same `problem_spec`, `spec_hash`,
`structure_key`, answer, and steps, but different prose. The verifier exposes a
`verify_spec()` entry point and the pipeline stores `problem_spec` as canonical
JSON plus `spec_hash` in Parquet. Verification receipts also bind
`problem_spec_sha256`.

The linear generators share a `structure_family` and `seed_scope`, so task
creation and self-tests use the same parameter instance for both framings and
the pipeline computes one `structure_hash` from
`make_structure_hash(structure_family, structure_key)`. This keeps split
assignment and framing-cap accounting shared across framings.

The other two pilot verifiers remain legacy prose-based until they are migrated.

## Problem

The Phase 0 verifiers recover mathematical objects from exact English templates.
That is adequate for three pilots, but it will not scale to `word_problem`,
`inverse`, `error_detection`, proof framings, or Tier 2 rewrites. A verifier must
not have to guess the mathematics from arbitrary prose.

The rule for Wave 1 should be: **verify the mathematics from a canonical,
machine-readable specification; treat prose as a presentation layer.**

## Proposed Contract

Each `RawProblem` carries an immutable `problem_spec` alongside its prose. The
spec is a canonical JSON object with a versioned, generator-specific schema.

```json
{
  "spec_version": 1,
  "task_type": "solve_linear_system",
  "domain": {
    "coefficients": "integer",
    "unknowns": "rational"
  },
  "inputs": {
    "A": [[1, 0], [0, 1]],
    "b": [[-3], [2]]
  },
  "answer_schema": {
    "kind": "matrix",
    "rows": 2,
    "columns": 1,
    "elements": "rational"
  }
}
```

The exact shape is generator-specific, but the contract is shared:

- `spec_version` selects a versioned JSON Schema.
- `task_type` is a discriminated union such as `solve`, `evaluate`,
  `verify_claim`, `find_error`, or `prove`.
- `inputs` contains only public mathematical inputs. It never contains the
  generated answer, solution witness, or verifier-only shortcut.
- `answer_schema` describes the expected candidate type and dimensions.
- Numbers use exact encodings. Integers may be JSON integers; non-integer
  rationals should be explicit numerator/denominator objects; symbolic
  expressions should use a versioned AST encoding rather than ambiguous
  free-form strings.
- `error_detection` specs may include a flawed derivation as public input, but
  not the correct diagnosis.

### Presentation Fields

The prose row remains the human-facing rendering:

- `problem`: symbolic or natural-language statement.
- `framing_type`: `symbolic`, `word_problem`, `inverse`, `error_detection`, or
  `proof`.
- `solution_steps`: optional presentation/reasoning steps.

Changing prose must not change `problem_spec`.

## Identity and Structural Hashes

Add two separate hashes:

- **`spec_hash`:** SHA-256 of canonical JSON for the complete spec. It identifies
  the exact mathematical task and is included in verification receipts.
- **`structure_hash`:** SHA-256 of a generator-defined canonical
  `structure_projection(spec)`. The projection removes presentation and may
  abstract parameter values according to a reviewed structural policy.

A generator must define and test its projection. The safe default is to include
all mathematically meaningful spec fields, excluding only prose metadata. A
projection that groups inverse or error-detection variants with a base task must
be conservative: if two tasks could leak solution information to each other,
they belong in the same train/test structure group.

This gives the desired behavior:

- Symbolic and word-problem renderings of the same spec share both hashes.
- Distinct parameter instances may share `structure_hash` without sharing
  `spec_hash`, allowing controlled framing caps.
- Train/test assignment continues to use `structure_hash`.
- Verification receipts bind `spec_hash`, prose, steps, and candidate answer.

## Verifier Contract

Wave 1 verifiers should implement a spec-level entry point:

```python
class SpecVerifier(Protocol):
    verifier_id: str
    supported_spec_versions: tuple[int, ...]

    def verify_spec(
        self,
        spec: Mapping[str, object],
        candidate_answer: str,
        steps: Sequence[str] | None = None,
    ) -> VerificationResult:
        ...
```

The verifier must:

1. Validate the spec version and schema before doing mathematics.
2. Derive the answer independently from public inputs. It must not import or
   call the generator's construction path.
3. Check the candidate using exact symbolic/arithmetic/SMT/formal methods.
4. Verify every supplied step before claiming L3.
5. Bind its result to `spec_hash` (and any steps/answer hashes already used by
   the Phase 0 receipt contract).

A legacy adapter may keep the Phase 0 prose verifiers available for old rows,
but new Wave 1 generators should require specs. `verify_answer(row, candidate,
steps=None)` should prefer `row["problem_spec"]` and use prose parsing only for
explicitly marked legacy rows.

## Tier 1 Framings

1. Generate the canonical spec once.
2. Render it into one or more prose framings with deterministic templates.
3. Verify the answer and steps from the spec.
4. Run a separate deterministic prose/spec consistency check. For template
   renderings this can be a round-trip render/extract test or a reviewed
   renderer invariant test.
5. Reject any row whose prose does not faithfully represent the spec.

The answer verifier is not weakened by prose variation because it never relies
on the prose to recover the mathematical object.

## Tier 2 Natural-Language Enrichment

Tier 2 may rewrite prose and explanations, but it must not edit the spec.

Required gates:

- The original spec and `spec_hash` remain unchanged.
- The generated answer is re-derived from the spec and checked exactly.
- Every intermediate equation/checkpoint is checked before claiming L3.
- A deterministic alignment check establishes that the rewritten prose still
  describes the spec. If reliable alignment cannot be established, the rewrite
  is rejected rather than assumed correct.
- The final dataset row records model/license provenance for the prose while
  preserving the programmatic mathematical provenance.

## Recommended Migration

1. Approve the spec/projection contract before adding Wave 1 generators.
2. Add `problem_spec` and `spec_hash` to the Parquet schema and receipt model.
3. Retrofit one pilot (linear systems) to prove spec-only verification and
   multiple prose framings.
4. Add tests that the same spec with different prose yields the same verdict,
   while any mathematical spec mutation invalidates the receipt.
5. Require specs for all new generators; keep legacy prose verifiers only for
   Phase 0 compatibility.

## Open Decisions

- Exact JSON AST encoding for symbolic expressions.
- Which spec fields are structural for each generator.
- How strict Tier 2 prose/spec alignment must be before a rewrite is accepted.

The key recommendation is to make the spec the source of mathematical truth
before Wave 1, not after millions of rows have been generated.
