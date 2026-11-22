# Reproducing the final experiment

## Final presentation notebook

[notebooks/02_final_analysis.ipynb](notebooks/02_final_analysis.ipynb) is the executed final research presentation. All 21 cells completed successfully with no retraining; hashes confirmed the original notebook and saved experiment artifacts were unchanged. Independent visual inspection of rendered figures was not completed.

After installing the recorded experiment dependencies, install `matplotlib jupyter ipykernel nbformat nbclient` in the same environment. See [README section 5](README.md#5-read-and-run-the-final-research-notebook) for Windows/macOS commands and kernel selection. Open the final notebook and restart/run all cells. It resolves paths from the repository root or `notebooks/`, requires the original dataset, and reads `results/final_experiment/`. It calls the shared verifier and checks paired ablations; no search, model fitting, or comparison-file writes occur. Its final cell displays the recorded experiment versions and active notebook versions.

The notebook distinguishes fixed-setting CV, selection CV, and the previously explored holdout; residuals use actual minus predicted. Section 10 contains Ha’s pending-analysis placeholder. The original notebook remains the preliminary experiment and should not be rerun as the final presentation workflow. Training commands below remain a separate, optional workflow.


For complete Windows PowerShell and macOS Terminal setup instructions, start with
[README.md](README.md). Run from the repository root with Python 3.12 and the
original uncompressed dataset at `data/listings.csv`:

```powershell
python -m venv .venv-experiment
.venv-experiment/Scripts/python.exe -m pip install -r results/final_experiment/requirements.txt
.venv-experiment/Scripts/python.exe -m pip install pytest
.venv-experiment/Scripts/python.exe -m airbnb_experiment --stage verify
.venv-experiment/Scripts/python.exe -m pytest tests -q
.venv-experiment/Scripts/python.exe -m airbnb_experiment --stage compare
```

On macOS, create the environment with `python3.12 -m venv .venv-experiment`
and substitute `./.venv-experiment/bin/python` in the commands above. The commands
verify saved results and generate comparisons without rerunning the experiment.
For optional training, use `--stage full --output results/my_experiment`.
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
