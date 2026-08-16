# Diagnostic FMANet model card

## Model purpose

Diagnostic FMANet is a scenario-level classifier for four simulated SiC
traction-inverter conditions. It was designed to separate mechanisms that are
ambiguous in a single modality, particularly healthy operation versus
resistance aging and resistance aging versus cooling degradation.

## Inputs

- Electrical branch: 8 × 901 synchronized samples.
- Thermal branch: 3 × 201 junction-temperature samples.
- Physics branch: 39 base features plus 18 diagnostic indicators.
- Conditioning input: normalized speed command and load command.

Normalization statistics are fitted only on the training split and saved with
each network.

## Architecture

The electrical encoder uses three 1-D convolutions (32/64/96 filters; kernels
9/7/5), batch normalization, ReLU activation, temporal downsampling, global
average pooling, and a 48-unit latent layer. The thermal encoder uses three
dilated 1-D convolutions (24/48/64 filters; kernels 11/7/5; dilation 1/2/4),
global average pooling, and a 48-unit latent layer. The feature encoder maps
the physics vector through 96 and 48 units.

A 32-unit operating-point encoder generates a sigmoid gate for each 48-unit
modality representation. The gated representations are augmented by
electrical×physics and thermal×physics elementwise interactions. The fusion
head uses 144 and 64 hidden units followed by four-class softmax output.

During training, at most one complete modality is replaced by its normalized
mean in 30% of reads. This regularizes the fusion and defines the missing-
modality stress-test convention.

## Training and selection

Each network uses Adam, batch size 32, initial learning rate 5×10⁻⁴, piecewise
decay, L2 regularization 7×10⁻⁴, gradient clipping, and at most 90 epochs.
Early stopping and output selection use validation accuracy. The reported
ensemble averages class probabilities from seeds 26000, 26001, and 26002.
Architecture and seeds were frozen before blind evaluation.

## Reported performance

On 399 untouched v1 blind scenarios:

| Method | Accuracy | Balanced accuracy | Macro-F1 | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| Reference fusion ensemble | 0.8095 | 0.8100 | 0.8095 | 0.3869 | 0.2355 |
| Diagnostic FMANet ensemble | 0.8546 | 0.8550 | 0.8562 | 0.3394 | 0.1937 |

FMANet recall was 0.83 for cooling degradation, 1.00 for gate open, 0.79
for healthy operation, and 0.80 for resistance aging. The bootstrap accuracy
interval and McNemar test are reported in the root README.

## Limitations and prohibited use

The model must not be represented as a vehicle-ready diagnostic, safety
controller, or predictor validated on physical failures. Scores are calibrated
only within the simulated domain. Retraining, threshold adjustment, or feature
selection on the blind set invalidates the frozen-test claim.
