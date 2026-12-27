# Audit Manifests

Small JSON manifests for generation runs may be committed here. Generated
Parquet shards and other dataset artifacts remain ignored by Git.

A manifest records the code revision, configuration, dependency versions,
generator and verifier versions, seeds, acceptance/rejection counts, and output
hashes. It is a reproducibility receipt, not a substitute for testing verifier
correctness.
