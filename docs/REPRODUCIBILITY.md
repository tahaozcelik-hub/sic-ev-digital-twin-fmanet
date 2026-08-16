# Reproducibility contract

## Frozen objects

- Scenario identity and parameters are fixed before simulation in CSV.
- Development, blind, and reported-v1 manifests are versioned separately.
- Training and ensemble seeds are explicit in `default_config.m`.
- The blind set is not a validation or hyperparameter-selection resource.
- Archived arrays and networks are verified against SHA-256 digests before
  reported-result evaluation.
- Every generated run has an isolated artifact directory.

## Levels of reproduction

`buildtool test` checks repository structure, manifest invariants, and feature
calculation without running Simscape. `run_smoke` performs eight serial model
simulations. `run_reproduction` verifies and evaluates frozen v1 artifacts.
`run_full_study` performs corrected v2 simulation, training, and blind
evaluation. These levels differ in cost and in the claim they verify.

## Expected numerical variation

Frozen-model inference should reproduce the archived predictions and metrics
within floating-point tolerance on a compatible MATLAB release. GPU training
can vary slightly across drivers and hardware even with fixed random seeds.
For a rerun, report the mean and standard deviation across the fixed seeds and
retain the complete run folder. Never replace archived v1 values silently.

## Environment record

The reference environment is MATLAB R2024b on Windows with the products listed
in README. Before depositing a release, save `ver`, GPU information, operating
system, repository commit, and the release-manifest digest alongside the run.
