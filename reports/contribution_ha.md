# Ha's contribution

Branch `analysis`, built on `validation` at `8206c9f`. Nothing here replaces `results/final_experiment/` or `airbnb_experiment/`.

## Done in this branch

- Data-quality and parser audit, without changing the sample or the regexes. `analysis/audit.py`, `reports/data_quality_audit.md`, `results/analysis/data_quality/`.
- Parser unit tests that call the shared `engineer_features` and `load_and_clean`. `tests/test_analysis_parsers.py`. The suite is Thai's 8 tests plus these 5.
- Reused-holdout error tables and figures for the saved selected model. `analysis/holdout_errors.py`, `results/analysis/holdout/`, `results/analysis/figures/holdout_*.png`.
- Local out-of-fold refit of the selected XGBoost configuration and the same error tables. `analysis/oof.py`, `results/analysis/oof/`. Fold MAE is not bit-identical to the saved tuning file; the gap is recorded in `results/analysis/oof/run_info.json`.
- Grouped and column permutation importance on out-of-fold validation rows. `analysis/importance.py`, `results/analysis/oof/permutation_importance_*.csv`, `results/analysis/figures/permutation_importance_*.png`.
- Raw-versus-log and price-cap sensitivity, scored in USD on training folds only, and not used to select a model. `analysis/robustness.py`, `results/analysis/robustness/`.
- Writer's memo: `reports/analysis_memo_for_writer.md`.
- Section 10 of `notebooks/02_final_analysis.ipynb` now points at these artifacts. Cells 0–16 and the original ablation, evaluation, and reproducibility cells were not rewritten.

## Not changed

- Shared preprocessing, the four-group ablation, tuning, and the selected-model holdout predictions. Those remain Thai's.
- No commit and no push from this work session.
