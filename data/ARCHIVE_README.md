# SiC EV Diagnostic FMANet reproduction archive

This archive contains the frozen v1 data, calibration, validation objects,
and six trained networks required to reproduce the reported blind evaluation.
It accompanies the `SiC EV Electrothermal Digital Twin and Diagnostic FMANet`
software repository, release v1.0.0.

Unpack the archive as `dist/sicev_fmanet_reproduction_v1` in a clean clone,
then run the following in MATLAB R2024b:

```matlab
startup
run_reproduction
```

`release_manifest.csv` lists the path, byte count, and SHA-256 digest of every
archived file. The workflow verifies the full ledger before loading a dataset
or network. The reported v1 populations contain 999 development and 399 blind
scenarios; the reason is documented in the repository data card.

The data are simulation outputs and are not HIL or hardware measurements.
See `LICENSE_DATA.md` for the intended data license. MATLAB and the required
toolboxes are not included.
