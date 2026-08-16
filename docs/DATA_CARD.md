# Dataset card

## Task and labels

The task is four-class, scenario-level diagnosis:

- `healthy`: component and coolant variation inside the nominal envelope.
- `gate_open`: one of six gate commands inhibited from startup.
- `rds_aging`: overlapping but elevated on-state-resistance scale.
- `cooling_degradation`: reduced heat-transfer coefficient with a wider and
  warmer coolant distribution.

Direct generating parameters (`rds_scale`, `cooling_h`, faulted gate) are
recorded for traceability but excluded from predictors.

## Scenario populations

The corrected development manifest contains 1000 scenarios, 250 per class.
Within each class, 175/37/38 scenarios are assigned to
train/validation/test. The corrected blind manifest contains 400 scenarios,
100 per class, generated with seed 314159 and marked only as `blind`.

The reported v1 fusion contains 999 development scenarios because one
open-gate training scenario failed the cross-modality equality check. The
reported blind set contains 399 scenarios because one open-gate case failed
the same check. Their exact ledgers are retained as
`reported_development_scenarios.csv` and `reported_blind_scenarios.csv`.

## Modalities

- Electrical sequence: 8 channels × 901 samples at 100 kHz after a 1 ms
  startup discard (phase currents, phase voltages, speed, torque).
- Thermal sequence: 3 junction-temperature channels × 201 samples over
  100 ms.
- Base physics features: 39 loss, temperature, balance, waveform-statistic,
  and operating-point variables.
- Diagnostic features: 18 label-free, physics-normalized indicators.

All windows or modalities belonging to a physical scenario stay in the same
split. The primary FMANet decision is scenario-level.

## Uncertainty and randomization

Speed is sampled over approximately 1000--2400 rpm and load over 30--70 N·m.
Nominal resistance, cooling coefficient, coolant temperature, sensor gain,
and measurement noise vary across scenarios. Class distributions overlap by
design; the target is not encoded by a single threshold. Dataset generator
v2 gives sensor, feature, and thermal uncertainty independent deterministic
seeds tied to `scenario_id`.

## Known limitations

The data are synthetic and share one model family. Class priors are balanced,
whereas field priors are not. Gate-open faults begin at startup in the frozen
study. The thermal extension is calibrated against the same simulation family,
not calorimetry or junction-temperature measurements. Domain transfer must be
tested before deployment.

## Distribution

Scenario ledgers and small tables are stored in Git. Full arrays and pretrained
models belong in the checksum-verified release archive described by
`data/registry.json`. The intended data license is CC BY 4.0.
