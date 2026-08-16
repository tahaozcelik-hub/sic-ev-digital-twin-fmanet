# Contributing

Keep scientific changes reviewable and traceable. Add or modify scenario
distributions through a new manifest version; do not edit a frozen ledger in
place. Never use blind labels for model selection. New model claims should
include fixed seeds, per-class metrics, calibration metrics, and an isolated
run folder.

Before opening a pull request, run `buildtool test`. Changes to the Simscape
model or generator should also pass `run_smoke`. Do not commit MAT datasets,
trained networks, checkpoints, generated figures, `slprj`, or simulation
caches. Use short English comments that explain physical or methodological
decisions rather than restating code.
