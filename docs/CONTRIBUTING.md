# Contributing

The project is in its local Phase 0 stage. Contributions should preserve the
core rule: **never trade verification correctness for generation throughput**.

## Adding a Generator and Verifier

1. Implement the generator and its verifier in separate modules.
2. Give each a stable, versioned ID. A behavior change requires a new version.
3. Construct the problem independently of the candidate-checking path. The
   verifier must derive or check the answer from the problem, not trust the
   generator's stored answer.
4. Reject malformed problems, degenerate cases, ambiguous answers, and invalid
   domains.
5. If solution steps are supplied, verify every step and claim L3 only when all
   steps pass. Never silently remove failed steps to claim an L2 row.
6. Define a reviewed `structure_key`; accidental constant-only variants must not
   bypass deduplication.
7. Add deterministic generation, wrong-answer mutation, wrong-step, parser, and
   regression tests.
8. Run `uv run mathfactory selftest --samples 1000 --generator <id>` and inspect
   generated examples for mathematical and wording quality.

## Pull Request Quality Gates

```powershell
uv run ruff check src tests
uv run pytest
uv run mathfactory selftest --samples 1000
```

Keep generated datasets, model weights, local caches, and secrets out of Git.
Commit only small source fixtures and meaningful audit manifests.

## Reporting Verifier Bugs

Include the verifier ID, problem, candidate, expected result, actual result, and
a deterministic seed where possible. A model-assisted audit may help diagnose
the issue, but the final regression test and verification must be deterministic.

## Licensing

The project code is Apache-2.0; datasets and documentation are CC-BY-4.0.
See [LICENSING.md](LICENSING.md). Preserve the license files and attribution
when redistributing.
