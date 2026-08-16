# Digital-twin scope and evidence

## Intended use

The model is intended for controlled, repeatable studies of inverter-fault
signatures and multimodal diagnosis across randomized traction operating
points. It is suitable for method development, ablation studies, robustness
experiments, and generation of simulation-domain benchmark data.

## Physical boundary

The modeled boundary contains an 800 V source and DC link, a three-phase B6
voltage-source inverter, a FEM-parameterized PMSM, field-oriented control,
mechanical load, device-loss calculation, junction-to-coolant thermal paths,
fault injection, and overtemperature protection. The inverter target is the
Infineon HybridPACK Drive CoolSiC FS03MR12A6MA1B class (1200 V, 400 A).

The main simulation uses a switching-loss-table representation rather than a
manufacturer SPICE subcircuit. It resolves control, phase waveforms, device
losses, and thermal state efficiently enough for population studies. It does
not resolve package ringing, common-mode EMI, detailed gate-loop parasitics,
or aging chemistry.

## Fault controls

- `faulted_gate` and `fault_time_s`: inhibit one of six gate commands.
- `rds_scale`: scale the MOSFET conduction characteristic to represent an
  observable resistance-aging mechanism.
- `cooling_h`: vary the coolant-side heat-transfer coefficient.
- `coolant_C`: vary inlet/boundary coolant temperature.

These are simulation controls and labels, never classifier inputs. The
classifier receives only measurable or estimable electrical signals,
temperatures, loss-derived features, and operating commands.

## Evidence supplied

1. Device, switching, thermal, and protection parameters are explicit in the
   model-building source and configuration.
2. Every scenario is frozen in a CSV ledger before simulation.
3. Dataset generator v2 derives all modalities from one SimulationOutput and
   never changes scenario parameters during a retry.
4. Measurement uncertainty is deterministic at scenario level and seeded
   separately from scenario creation.
5. A reduced thermal representation is calibrated on development data and
   compared with long-horizon Simscape trajectories.
6. Model selection uses development splits; a separately seeded blind set is
   evaluated with frozen networks.
7. Missing-modality and sensor-noise stress tests do not update model weights.

## Claims that are not supported

No HIL, dynamometer, vehicle, or field measurements are included. Therefore
the repository does not claim hardware validation, real-world diagnostic
accuracy, remaining-useful-life prediction, causal identification of physical
damage, or safety certification. A future validation campaign should compare
currents, voltage, torque, loss, and junction-temperature estimates over a
predeclared operating grid and fault-severity grid.
