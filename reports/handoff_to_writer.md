# Handoff to Le Gia Han Dang

## Final presentation available

Use [02_final_analysis.ipynb](../notebooks/02_final_analysis.ipynb) as the main research narrative and figure/table source. It contains all eleven planned sections and 21 successfully executed cells. The Python modules and saved artifacts remain authoritative; the notebook imports preprocessing and reads verified results without retraining. The original notebook remains preliminary. See [README section 5](../README.md#5-read-and-run-the-final-research-notebook) for execution instructions.

Sections 5–6 provide fixed-setting CV and feature-ablation evidence; section 7 presents tuning and selection; sections 8–9 label the reused holdout and provide diagnostics. Preserve the captions’ SD-versus-confidence-interval distinction, the R² label, and the actual-minus-predicted residual convention. Use the executed, artifact-derived values rather than typing new numerical claims from memory.

Ha’s additional analysis remains pending in section 10; do not describe it as completed. Review rendered figures and tables before submission, since independent visual QA was not completed during initial notebook creation. The original notebook and final artifact hashes were unchanged by execution.


Verified counts: 8,695 raw listings; 7,373 retained; 5,898 training; 1,475 test. Removed 1,243 missing/unparseable prices, zero nonpositive prices, 10 below $20 and 69 above $1,500.

B: accommodates, bedrooms, bathrooms, beds, number_of_reviews, review_scores_rating, minimum_nights; categorical room_type, property_type, host_is_superhost. L: latitude, longitude, distance_to_chicago_center_km, neighbourhood_cleansed. A: wifi, parking, air_conditioning, kitchen, washer, dryer, pool indicators plus amenity_count. B/B+L/B+A/B+L+A have 10/14/18/22 raw inputs.

Keep four stages distinct:
1. Preliminary holdout: results/preliminary_results.csv, original notebook comparisons.
2. Fixed-setting CV: cv_summary.csv and cv_fold_results.csv, twelve configurations and five shared shuffled training folds, seed 42. Means and sample SD describe fold variation.
3. Tuning/selection CV: tuning_results.csv, twelve random candidates for each RF/XGB feature group, 96 total. Search scores use negative errors and population SD. Selection includes fixed candidates; minimize MAE, then RMSE, raw input count, lexical group/model, canonical parameters.
4. Reused holdout: final_evaluation.csv after refitting selected configuration on all training rows; not independent confirmatory evidence.

Winner: XGB B+L+A; n_estimators=300, max_depth=7, learning_rate=.06, subsample=.8, colsample_bytree=1, min_child_weight=5, reg_lambda=5. Selection CV MAE $76.2962801705, RMSE $124.5592295062. Reused holdout MAE $77.3157654543, RMSE $131.6217278313, R² .6264175148. R² is not Pearson R. Decimal CSV serialization changes recalculated dollar errors by about 1e-7; restoring float32 reproduces stored values.

Imputation (numeric median, categorical mode) and one-hot encoding fit within folds; unknown categories are ignored. Fixed defaults are in make_pipeline; search spaces and package versions are in metadata.json. Feature claims must use fixed-setting comparisons, not tuned versus fixed scores.

Use feature_ablation.csv and feature_ablation_interpretation.md for all twelve comparisons. Recommended tables: counts/filtering, twelve fixed CV results, selected parameters with labeled selection and reused-holdout metrics, paired ablations. Recommended figures: fixed MAE by group/model, paired fold gains, residual summaries with group counts.

Suggested wording: Location consistently reduced fixed-setting CV MAE. Amenities also reduced mean error, with smaller gains after location. These descriptive comparisons do not establish statistical significance or causality. Folds overlap; selected CV has selection optimism; holdout was previously inspected. Random listing splits do not establish future, new-host, or new-location performance. Advertised nightly price is not realized revenue.
