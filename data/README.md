# Data layout

`manifests/` contains scenario parameters and split assignments. The
`development_scenarios.csv` and `blind_scenarios.csv` ledgers drive corrected
v2 regeneration; files prefixed with `reported_` describe the exact v1 fused
populations. `smoke_scenarios.csv` contains two cases per class.

`release_manifest.csv` is the checksum ledger for the external data/model
archive. `registry.json` is completed after a DOI is minted. Only the small
thermal calibration artifact is tracked directly in this directory.
