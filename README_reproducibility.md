# Artifact and provenance notes

[README.md](README.md) is the primary entry point for setup, verification, notebook execution and optional training. This companion documents interpretation and provenance only.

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

Incremental amenity improvement relative to B+L is
`100 * (MAE_B+L - MAE_B+L+A) / MAE_B+L`, not divided by B.
R2 improvements are absolute differences. Fixed-setting ablations should support
feature claims; tuned performance answers the separate model-selection question.

Artifact guide: cv_fold_results contains fixed-setting scores; cv_summary their means/sample SD; tuning_results candidate scores (negative errors, population SD); selected_model_params identifies the winner; final_evaluation contains reused-holdout scores; final_predictions contains actual/predicted prices keyed by raw row index; manifests record split order and training folds; filtering_log records exclusions; metadata records source hash, versions, seed, spaces and runtime. Derived ablation files contain paired gains and interaction contrasts. No serialized trained model is supplied.

The prediction CSV stores float32 values as short decimals. Float64 parsing changes dollar metrics by approximately 1e-7; verification allows 1e-6 absolute tolerance. Restoring float32 reproduces the saved metrics. Historical timestamp, source revision, full estimator defaults, and per-fold predictions were not recorded. Do not infer these from file timestamps. verification_provenance.json records the present audit and artifact hashes, not historical provenance.

See reports/preprocessing_parity.md and the two teammate handoffs. R2 means coefficient of determination, not Pearson correlation. Saved fold metrics can be checked for consistency but cannot independently prove historical execution without fold predictions or retraining.
