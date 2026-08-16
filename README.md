# SiC EV electrothermal digital twin and Diagnostic FMANet

This repository contains the reproducible research workflow for fault
diagnosis in an 800 V SiC electric-vehicle traction drive. A physics-based
Simscape model generates synchronized electrical, loss, and junction-
temperature observations for four conditions: healthy operation, open-gate
fault, increased on-state resistance, and cooling degradation. Diagnostic
FMANet combines the three observation domains while conditioning their
contribution on speed and load.

On the untouched reported confirmation set, the three-seed Diagnostic FMANet
ensemble reached **85.46% accuracy** and **85.62% macro-F1**, compared with
80.95% accuracy for the reference fusion ensemble. The bootstrap 95%
confidence interval for FMANet accuracy was 81.95--88.72%, and the paired
exact McNemar test against the reference ensemble gave *p*=0.00143.

## What is reproducible

The repository supports two distinct workflows.

1. **Reported-result reproduction** verifies the archived datasets and six
   frozen networks by SHA-256, then recomputes the blind metrics without
   training or tuning.
2. **Corrected end-to-end regeneration** simulates each frozen scenario once,
   derives all modalities from that same output, trains the frozen model
   families, and opens the blind set only after model selection.

The distinction is intentional. The original two-stage generator simulated
classical features and waveforms independently. A retry could change the
operating point in only one branch, so one development and one blind
open-gate scenario did not match during fusion. The reported results therefore
use 999 development and 399 blind scenarios. The corrected generator removes
that failure mode and uses the complete 1000/400 manifests. New results from
the corrected workflow must be reported separately; they must not be mixed
with the frozen numbers above.

## Quick start

Requirements: MATLAB R2024b, Simulink, Simscape, Simscape Electrical, Deep
Learning Toolbox, Statistics and Machine Learning Toolbox, and Parallel
Computing Toolbox. A supported GPU is optional.

```matlab
cd sic-ev-digital-twin-fmanet
startup
buildtool test
```

Run the eight-scenario model check:

```matlab
run_smoke
```

Recompute the reported blind evaluation after unpacking the release archive
under `dist/sicev_fmanet_reproduction_v1`:

```matlab
run_reproduction
```

Regenerate the corrected 1000/400 study:

```matlab
run_full_study
```

Every run writes to a timestamped folder under `artifacts/`; source files are
never used as output directories.

## Digital-twin scope

The supplied model is a **physics-based electrothermal simulation digital
twin** of a two-level SiC traction inverter and PMSM drive. It includes an
800 V DC link, 15 kHz PWM, datasheet-parameterized conduction and switching
losses, a four-time-constant thermal network, coolant boundary, dead time,
gate inhibition, resistance-aging and cooling-degradation controls, and a
latched overtemperature trip.

It is not a hardware-validated or HIL-validated twin. The evidence in this
release establishes model traceability, deterministic scenario generation,
internal electrothermal consistency, reduced-order thermal agreement, and
blind simulation-domain generalization. It does not establish field accuracy,
EMI fidelity, package-parasitic switching transients, or transfer to a
specific vehicle. See [DIGITAL_TWIN_SCOPE.md](docs/DIGITAL_TWIN_SCOPE.md).

## Repository map

```text
models/simulink/       Simulink/Simscape traction and electrothermal models
src/data/              Frozen-manifest, single-simulation dataset generator
src/features/          Physics-normalized diagnostic features
src/models/            Reference fusion and Diagnostic FMANet training
src/evaluation/        Blind, ablation, robustness, and efficiency analyses
data/manifests/        Full, blind, smoke, and reported scenario ledgers
results/reference/     Frozen reported experiment tables
archive/               Exact v1 scripts retained for provenance
workflows/             One-command smoke, reproduction, and full-study runs
```

## Data and pretrained models

Large MAT files and trained networks are intentionally not stored in Git.
`data/release_manifest.csv` records the exact file names, byte counts, and
SHA-256 digests. Deposit the local release bundle in Zenodo or IEEE DataPort,
then fill the DOI and download URL in `data/registry.json`. The scenario
manifests, result tables, and the calibration file are tracked here.

Code is released under the BSD 3-Clause License. The research data release is
intended for CC BY 4.0. MathWorks and device-vendor material retain their own
terms; see [THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Reproducibility policy

IEEE encourages authors to provide detailed methods, data, and code that
allow others to verify reported findings. This repository follows the IEEE
[research reproducibility guidance](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/research-reproducibility/)
and its guidance on [code and data repositories](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/authoring-tools-and-templates/tools-for-ieee-authors/).

The software citation metadata are in `CITATION.cff`. After Zenodo archives
the tagged release, add the resulting software DOI to that file and to
`data/registry.json`. The release checklist is in
[RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md).
