# Reported pipeline v1

These files are retained unchanged to document how the frozen reported
experiment artifacts were created. They are not on the default MATLAB path.

The v1 workflow generated classical features and waveform tensors in separate
simulation passes. Failed simulations could resample an operating point in one
pass, after which fusion rejected unequal records. This explains the retained
999/399 populations. Use `src/data/generate_digital_twin_dataset.m` for new
experiments; use these files only with the archived v1 data when auditing the
reported provenance.
