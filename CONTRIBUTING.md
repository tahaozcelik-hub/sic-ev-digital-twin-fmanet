# Contributing

Keep scientific changes reviewable and traceable. Scenario sets are frozen: add new sets at
the end of `src/v3_make_manifest.m` so that the identifiers of existing scenarios never
change, and do not edit `data/manifest_v3.csv` by hand. Never use blind-set labels for model
selection. New model claims should include five seeds, per-class metrics and the paired
comparison with the existing models on the blind set.

After a change, `python py/make_all.py` must run without a failed step and without a failed
"text check". Do not commit data sets, trained models, MATLAB caches or build output (see
`.gitignore`).
