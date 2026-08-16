# Experiment ledger

## Exploratory stage

Small 80-scenario tabular experiments produced approximately 0.33--0.59
accuracy across decision tree, RBF SVM, bagged trees, k-NN, and LDA models.
A first scenario-level 1-D CNN reached roughly 42% validation accuracy. These
runs established that the intentionally overlapping classes were not
separable by sample count alone and motivated multimodal, physics-guided
fusion. They are development history, not primary paper evidence.

## Reported v1 study

1. Generate 1000 randomized development scenarios independently for the
   classical and waveform paths.
2. Exclude cross-path scenario mismatches, leaving 999 fused scenarios.
3. Calibrate and validate the reduced thermal horizon using development data.
4. Compare classical, electrical-only, thermal-only, physics-only, and
   reference-fusion models over fixed seeds.
5. Select Diagnostic FMANet on validation evidence only.
6. Freeze three reference networks and three Diagnostic FMANet networks.
7. Generate the seed-314159 confirmation population; exclude one mismatch,
   leaving 399 blind scenarios.
8. Perform one-shot ensemble evaluation, paired testing, calibration metrics,
   and sensor/modality stress tests.

The exact v1 scripts are retained under `archive/reported_pipeline_v1`, and
the exact large artifacts are listed in `data/release_manifest.csv`.

## Corrected v2 protocol

The publication-quality generator consumes the full frozen manifests and
simulates each scenario once. Electrical sequences, loss/temperature features,
and thermal trajectories share the same source output. A retry repeats the
same scenario; it never resamples speed or load. All uncertainty streams are
scenario-addressable. The full corrected experiment is run by
`run_full_study` and produces new, separately named results.

## Interpretation of ablation evidence

The reported three-seed mean accuracies were 0.450 for electrical-only, 0.338
for thermal-only, 0.568 for physics-only, and 0.796 for reference fusion.
This is evidence that the modalities contribute complementary information;
it is not evidence that every branch is independently diagnostic. Diagnostic
FMANet adds mechanism-normalized indicators, operating-point gates, cross-
modal interactions, and missing-modality regularization to the reference.
