# Handoff to Le Hai Ha Ngo

## Final notebook and next contribution

Start from [02_final_analysis.ipynb](../notebooks/02_final_analysis.ipynb), the executed final presentation. All 21 cells ran successfully without retraining or changing experiment artifacts. Sections 5–9 already contain fixed CV, paired ablations, tuning comparisons, final metrics, and prediction diagnostics. See [README section 5](../README.md#5-read-and-run-the-final-research-notebook) for dependencies and kernel setup.

Your additional analysis is still marked pending in section 10. Add reviewed subgroup/data-quality or separately labeled robustness findings there, with source artifacts, group counts, and limitations. Reuse the notebook’s shared preprocessing and manifest alignment; do not duplicate model implementations or overwrite the verified run. Use **actual minus predicted** residuals consistently with section 9 (positive means underprediction). After integration, replace only the completed placeholder text and restart/run all cells. Inspect figures and tables visually before final submission; independent visual QA was not completed during initial notebook creation.


Import load_and_clean and engineer_features from airbnb_experiment.data. Call cleaned, filtering = load_and_clean('data/listings.csv'), then frame, groups = engineer_features(cleaned). Preserve the dataframe index: it is the raw CSV row index, not listing ID.

Read results/final_experiment/train_manifest.csv and test_manifest.csv. Select rows using frame.loc[manifest.row_index]; preserve order. Training fold IDs are 1–5. Join final_predictions.csv to frame by row_index with validate='one_to_one'. Check actual equals price. Calculate actual-prediction residuals and absolute errors; aggregate count and MAE by room_type, neighbourhood_cleansed, and explicitly documented price tiers. These plots require no training. Report small-group counts and treat subgroup findings as exploratory.

No serialized model is supplied. For feature importance only when necessary, reconstruct one pipeline with make_pipeline from airbnb_experiment.__main__, saved model and params from selected_model_params.json, and groups['Baseline + location + amenities']. Fit only manifest training rows and price. Use recorded package versions and seed 42. This single refit is separate from rerunning tuning. Explain encoded versus raw feature importance; do not make causal claims.

Preserve price bounds [20,1500], missing-price removal, bathroom fallback only when the numeric column is wholly missing, existing amenity regexes, downtown coordinates (41.8781,-87.6298), feature order, and fold-local preprocessing. If a parser error is discovered, record examples and affected rows/features; coordinate with Viet before shared changes. Version the correction and regenerate affected CV, tuning and final results in a fresh directory. Never silently replace this run. Log-price robustness is a separately labeled analysis.
