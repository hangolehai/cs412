# Reproducing the final experiment

Run from the repository root with a working Python 3.12 environment:

```powershell
python -m venv .venv-experiment
.venv-experiment/Scripts/python.exe -m pip install pandas numpy scikit-learn xgboost pytest
.venv-experiment/Scripts/python.exe -m pytest tests -q
.venv-experiment/Scripts/python.exe -m airbnb_experiment
```

On Unix, substitute `.venv-experiment/bin/python`. After a completed run, install
`results/final_experiment/requirements.txt` for the recorded package versions.
Use `--data PATH` for CSV or gzip input, and `--output PATH` for a fresh run directory.
Completed output directories cannot be overwritten. The original notebook and
preliminary results are preserved. The original local environment had a missing
interpreter; the isolated environment uses newer dependencies, recorded in metadata.

The module is the executable notebook-equivalent. Cleaning and feature engineering
are reusable in `airbnb_experiment.data`. `engineer_features` returns an independent
frame and a mapping of group names to ordered (numeric, categorical) column lists.
Teammate 2 should import these functions; parser changes require a new documented run.
Log-target robustness is a separate experiment, excluded from primary selection.

The split seed, KFold seed, estimator seeds, and search seed are 42. Five shuffled
training-only folds are shared by all configurations. Imputation and encoding are
fit inside each fold. Twelve random candidates per tree algorithm and feature group
produce 96 candidate rows. Search scores retain sklearn's negative-error convention;
CV summary and final metrics use positive dollar errors. Standard deviations are
sample standard deviations across folds, not confidence intervals.

Selection uses mean CV MAE, then RMSE, fewer raw inputs, and stable lexical order.
Selection scores are optimistically influenced by searching. Final test results
reuse a holdout previously examined during exploratory comparison and are not
independent confirmatory evidence. Random listing splits do not validate future,
new-host, or new-location performance. Target is filtered advertised nightly price.

The authoritative preliminary local result is MAE 77.65, RMSE 131.25, R2 .6285.
The prompt's different result is not substituted for this record.

Incremental amenity improvement relative to B+L is
`100 * (MAE_B+L - MAE_B+L+A) / MAE_B+L`, not divided by B.
R2 improvements are absolute differences. Fixed-setting ablations should support
feature claims; tuned performance answers the separate model-selection question.

## Verification and comparison without training

From the repository root, use the existing environment:

```powershell
.venv-experiment/Scripts/python.exe -m airbnb_experiment --stage verify
.venv-experiment/Scripts/python.exe -m airbnb_experiment --stage compare
.venv-experiment/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
```

Verification prints recomputed metrics and fails on inconsistent artifacts. Compare writes feature_ablation.csv, feature_interactions.csv, and feature_improvements.csv in --output. It does not train. The standalone verifier is tests/verify_experiment_outputs.py. Put the detailed source CSV at data/listings.csv. Install recorded dependencies with pip install -r results/final_experiment/requirements.txt and install pytest separately.

For a full rerun, use --stage full --output results/new_experiment. The original full run recorded 4607.185 seconds (76.8 minutes); this is historical, not a runtime guarantee. Independent cv/tune stages are deferred because the working runner interleaves them; verify/compare avoid that refactor.

Artifact guide: cv_fold_results contains fixed-setting scores; cv_summary their means/sample SD; tuning_results candidate scores (negative errors, population SD); selected_model_params identifies the winner; final_evaluation contains reused-holdout scores; final_predictions contains actual/predicted prices keyed by raw row index; manifests record split order and training folds; filtering_log records exclusions; metadata records source hash, versions, seed, spaces and runtime. Derived ablation files contain paired gains and interaction contrasts. No serialized trained model is supplied.

The prediction CSV stores float32 values as short decimals. Float64 parsing changes dollar metrics by approximately 1e-7; verification allows 1e-6 absolute tolerance. Restoring float32 reproduces the saved metrics. Historical timestamp, source revision, full estimator defaults, and per-fold predictions were not recorded. Do not infer these from file timestamps. verification_provenance.json records the present audit and artifact hashes, not historical provenance.

See reports/preprocessing_parity.md and the two teammate handoffs. R2 means coefficient of determination, not Pearson correlation. Saved fold metrics can be checked for consistency but cannot independently prove historical execution without fold predictions or retraining.
