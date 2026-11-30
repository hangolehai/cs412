# Memo for the report writer (Han)

Numbers below were computed on this machine from the saved artifacts or from a local refit. They are predictive associations, not causal effects. Do not quote a within-tier R²: inside one price band the denominator is small, so R² is often negative even when the MAE is small. Quote MAE and mean signed error (actual − predicted; positive means underprediction).

## What to use from Thai, unchanged

Fixed-setting five-fold CV, from `results/final_experiment/feature_ablation.csv`. Interaction convention in `feature_interactions.csv` is `MAE(B+L) + MAE(B+A) − MAE(B) − MAE(B+L+A)`. A negative value means the combined gain is smaller than the sum of the two separate gains. Thai's prompt writes the same contrast with the opposite sign.

For XGBoost, location added to baseline reduces mean MAE by $8.73 (9.70%, paired SD $0.82, 5/5 folds). Amenities added to baseline reduce it by $5.57 (6.18%, SD $1.63, 5/5). After location is already included, amenities reduce MAE by a further $3.82 (4.69% of the B+L MAE, SD $1.49, 5/5). After amenities are already included, location reduces MAE by a further $6.98 (8.26%, SD $0.51, 5/5). The XGBoost interaction mean is −$1.75 (SD $0.85) and is negative on all five folds, so the two groups overlap rather than stacking fully. Random Forest shows the same pattern with a larger overlap (−$3.98). Linear Regression's amenity gain is smaller and is negative on one fold.

Selected model, from `selected_model_params.json` and `final_evaluation.csv`: XGBoost, B+L+A. Selection CV MAE $76.30. Reused-holdout MAE $77.32, RMSE $131.62, R² 0.626. The holdout was already used in preliminary comparisons.

## Ha's findings

1. **Expensive listings are underpredicted.** On the reused holdout (`results/analysis/holdout/expensive_listings.csv`), the $600–$1,500 tier (n=113) has MAE $277.26 and mean signed error +$249.76; 85.0% of those listings are underpredicted. Listings below $600 (n=1,362) have MAE $60.73 and mean signed error −$24.90 (the model predicts them a bit high). The same pattern appears in out-of-fold training predictions (`results/analysis/oof/oof_error_by_price_tier.csv`): the top tier (n=446) has MAE $256.42 and mean signed error +$221.81, with 85.4% underpredicted. Tiers were fixed in advance: $20–99, $100–199, $200–349, $350–599, $600–1,500.

2. **Room type.** Holdout MAE is $87.97 for entire homes (n=1,108) and $43.86 for private rooms (n=346). Hotel rooms (n=18) and shared rooms (n=3) are too small to interpret. Out-of-fold MAEs are $87.50 (entire home, n=4,565) and $36.27 (private room, n=1,251).

3. **Permutation importance, out-of-fold validation rows only.** Shuffling a whole group with one shared permutation (`results/analysis/oof/permutation_importance_groups.csv`, 5 folds × 10 repeats) increases MAE by $97.79 for baseline features (SD $4.37), $26.62 for location (SD $2.07), and $11.17 for amenities (SD $1.48). Location matters more than amenities, and both matter less than the baseline block. Among single columns, the largest MAE increases are accommodates $19.93, minimum nights $17.34, and distance to downtown $15.13. Latitude, longitude, distance, and neighbourhood share information, so a single-column number understates location. This is not the impurity chart in `results/top_feature_importances.png`.

4. **Log-price is a sensitivity check, not a new selected model.** On the same folds and the fixed XGBoost settings, training on log price and scoring in USD lowers mean MAE from $77.87 to $73.82 but raises mean signed error from −$0.50 to +$18.23 and slightly worsens RMSE ($125.78 to $127.22). The log model underpredicts on average. Source: `results/analysis/robustness/robustness_results.csv`. These absolute MAEs are a local refit; they are about $0.35 above Thai's saved fixed-setting mean and were not used to choose the model.

5. **The $1,500 cap changes the population.** Fixed XGBoost, raw price, mean validation MAE: cap $1,000 → $69.32 (7,253 listings); cap $1,500 → $77.87 (7,373); cap $3,000 → $84.66 (7,415); no cap → $105.49 (7,442). The $1,000 comparison is an easier population, not a pure gain from the cutoff. Training with no cap and then scoring only validation rows priced at or below $1,500 still gives MAE $90.84, worse than $77.87 when those extremes are excluded before training. Source: `results/analysis/robustness/cutoff_sensitivity.csv`.

## Data-quality limits to mention

- 1,243 listings dropped for a missing price have fewer reviews (mean 20.9 versus 73.2; 39.1% versus 12.5% have no `last_review`). The cleaned sample under-represents inactive listings. `reports/data_quality_audit.md`.
- 202 near-duplicate groups (643 rows). **81 groups (316 rows) have members in both the training and test manifests**, so the reused holdout can look slightly optimistic. Nothing was removed.
- No duplicate listing IDs and no retained coordinates outside the Chicago box. Empty amenity lists: 2 retained listings, both in training; they are coded as all-absent, which is not the same as unknown.
- Parser rules were not changed. Dishwasher, hair dryer, and pool table are correctly excluded. A few dozen listings mention a garage or kitchen-like string that the current rules do not flag.

## Suggested figures and tables

- Thai's fixed-setting MAE chart and paired-gain chart (notebook sections 5–6).
- `results/analysis/figures/holdout_signed_error_by_tier.png` and `oof_signed_error_by_tier.png`, captioned as descriptive / exploratory.
- `results/analysis/figures/permutation_importance_groups.png`.
- Tables: `error_by_price_tier.csv` (holdout and OOF), `feature_ablation.csv` (Thai), `permutation_importance_groups.csv`.

## Labels

- Holdout tables: descriptive. The test set was already used for model comparison.
- Out-of-fold tables: exploratory. Parameters were chosen on these same folds, so there is mild selection optimism. This Mac's refit matches the selected parameters and seed, but fold MAE differs from `tuning_results.csv` by up to $0.81 (mean fold MAE $76.38 versus saved $76.30). Do not present the local fold scores as Thai's saved fold scores.
- Robustness: not used for model selection.
