# Release checklist

- [ ] Run `buildtool test` in a clean clone.
- [ ] Run `run_smoke` on MATLAB R2024b for Windows.
- [ ] Run `verify_release` on the unpacked reproduction archive.
- [ ] Run `run_reproduction` and compare every reference metric.
- [ ] Record MATLAB, toolbox, OS, CPU, and GPU versions.
- [ ] Confirm no blind-set tuning occurred.
- [ ] Inspect `git status` for data, checkpoints, caches, or personal paths.
- [x] Fill author, ORCID, repository URL, and version metadata.
- [ ] Add the DOI after the public release is archived.
- [ ] Confirm rights to redistribute the derived Simulink models.
- [ ] Deposit the data/model bundle under CC BY 4.0.
- [ ] Update `data/registry.json` with the permanent DOI and URL.
- [ ] Create an immutable Git tag matching the archive version.
- [ ] Cite both the software release and data archive in the manuscript.
- [ ] State explicitly that validation is simulation-domain, not HIL/hardware.
