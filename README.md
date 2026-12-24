# SiC EV traction-inverter electrothermal benchmark and mechanism-aware diagnosis

Code, simulation model, scenario manifest, firmware and result tables for the study

> S. T. A. Özçelik, "Fault-Mechanism-Aware Multimodal Diagnosis of SiC EV Traction
> Inverters Using an Electrothermal Simulation Benchmark" (release `v3.0.0`).

The benchmark is an 800-V two-level SiC inverter (Infineon FS03MR12A6MA1B data) with a
permanent-magnet synchronous machine in Simscape (MATLAB R2024b). Three fault mechanisms
that are usually studied on separate test benches occur in the same drive with independent
control of severity, operating point and sensor set:

| Class | Fault model |
|---|---|
| healthy | unit-to-unit on-resistance spread, sensor tolerances |
| gate-open | one gate blocked from an onset time inside the window, 20 % intermittent |
| on-resistance aging | on-resistance of one to three legs increased by 5–50 % |
| cooling degradation | coolant flow reduced from 10 to 0.8–5 dm³/min |

Every diagnostic input passes through a modelled sensor chain (offset, gain error, noise,
quantization, anti-aliasing filter, sensor lag). Three nested sensor tiers are evaluated:
**M** production sensors, **E** plus battery current and coolant outlet temperature,
**S** plus on-state voltage sensing.

**All results are simulation results.** No hardware measurement of the inverter is part of
this release; see "Scope" below.

## Main result

Blind-set accuracy (400 scenarios, mean of five seeds, %):

| Model | Tier M | Tier E | Tier S |
|---|---|---|---|
| FMANet (gated fusion network) | 68.0 | 68.5 | 91.7 |
| Eleven fusion networks, range | 67.6–69.2 | 67.8–69.2 | 90.2–91.8 |
| Gradient-boosted trees on the features | 71.2 | 71.4 | 93.1 |
| Rule chain (no learning) | 64.8 | 65.0 | 88.8 |

The sensor tier, not the classifier, determines what can be diagnosed. On-resistance aging
is not visible to production sensors at any simulated severity and needs on-state voltage
sensing. The fusion architecture does not matter: FMANet is not better than plain
concatenation, and its component controls are null. The mechanism knowledge pays off in the
model-based features (nominal thermal observer, healthy-referenced residuals, on-resistance
ratios), on which a tree ensemble is at least as accurate as every network. All tables are in
`results/tables/`.

## Repository map

```text
model/        Simscape model SiC_EV_ET_v3.slx, its builder, device data, loss and thermal models
src/          Scenario manifest generator, scenario runner, parallel worker, thermal validation
data/         manifest_v3.csv — the frozen scenario list: 2940 scenarios in 11 sets used in the paper
              and a 40-scenario pilot set used only for smoke tests
py/           Sensor layer and features, models, experiments, analyses, table and number generators
embedded/     C99 implementation of the diagnosis chain and timing benchmark (ESP32-H2)
figures/      TikZ/pgfplots sources and data of the paper figures
results/      tables/ (all result tables), embedded/ (serial log), validation/ (thermal checks)
paper/        Generated LaTeX tables and number macros used by the manuscript
```

## Data and trained models

Large files are attached to the GitHub release `v3.0.0`, not stored in Git. Unpack each
archive in the repository root; the folder names inside the archives match the paths the
scripts expect. `SHA256SUMS.txt` lists the digests.

| Archive | Unpacks to | Content |
|---|---|---|
| `sicev-v3-results.zip` | `results/` | every run of every experiment: predictions, trained networks (`.pt`), feature classifiers (`.pkl`) |
| `sicev-v3-datasets.zip` | `data/ds/` | model inputs after the sensor layer for all sets and sensor-layer variants |
| `sicev-v3-raw-simulations.zip` | `data/raw/` | noise-free simulation record of every scenario (`.mat`) |

## Reproducing the results

Python 3.13 with the packages in `requirements.txt` (CPU-only PyTorch is sufficient).

**1. Tables, numbers and figures from the stored runs** (about one minute; needs
`sicev-v3-results.zip` and `sicev-v3-datasets.zip`; the figure step needs a LaTeX
installation with `pgfplots`):

```bash
python py/make_all.py
```

This rewrites `results/tables/`, `paper/numbers.tex`, `paper/tab_*.tex`, `figures/data/` and
the figure PDFs. `paper_numbers.py` also checks the statements of the manuscript that cannot
be expressed as a single number ("text check" lines). One step, the desktop execution time of the
chain (`cost_chain.py`), reads raw simulation records; without `sicev-v3-raw-simulations.zip`
it is reported as failed and the shipped table is kept.

**2. Retraining** (needs `sicev-v3-datasets.zip`; hours on a desktop CPU). `run_experiments.sh`
lists every experiment in the order used for the paper, for example

```bash
python py/exp.py --exp main --procs 5      # 20 models x 3 tiers x 5 seeds
```

**3. Regenerating the simulations** (MATLAB R2024b with Simulink, Simscape and Simscape
Electrical; about 65 s per scenario and 4 GB of memory per MATLAB process):

```matlab
cd model;  build_v3_model          % rebuilds SiC_EV_ET_v3.slx from model/source
cd ../src; v3_make_manifest        % rewrites data/manifest_v3.csv and .mat (deterministic)
v3_worker(1, 6, ["dev" "blind"])   % worker 1 of 6; start the other five in separate sessions
```

followed by `python py/build_dataset.py --tag base --sets dev blind` for the sensor layer
and features.

**4. Microcontroller timing** — see `embedded/README.md`.

## Scope

The model layers are verified against the manufacturer's datasheet, an energy balance on
every scenario and an independent reduced-order thermal model (`results/tables/validation_*`),
but the benchmark is not validated against hardware. Accuracies are statements about the
simulated scenario population and sensor model, not expected field performance. The shifted
sets show that absolute accuracies and false-alarm rates change with the power-module
parameters; a hardware campaign is the necessary next step.

## Earlier release

Release `v1.0.0` belongs to an earlier version of this study and is superseded. That version
contained modelling errors that v3 removes (drive-controller parameterization, a closed-form
thermal surrogate, features computed from simulator-internal quantities). The simulation
model, the data and all experiments were rebuilt; the results of `v1.0.0` should not be used,
compared with or combined with the results of this release. The v1 files remain available
under the tag `v1.0.0`.

## License and third-party material

Original code: BSD 3-Clause (`LICENSE`). Data, result tables and trained-model parameters:
CC BY 4.0 (`data/DATA_LICENSE.md`). The Simscape model was developed from the MathWorks HEV
PMSM drive test harness and needs licensed MathWorks products; device data were transcribed
from the Infineon datasheet. See `NOTICE.md` and `docs/THIRD_PARTY.md`.

## Citation

See `CITATION.cff`. Please cite the article once it is published.
