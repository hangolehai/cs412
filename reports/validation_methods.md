# Validation and tuning contribution

We retain the original 80/20 split of 7,373 listings (seed 42). On the 5,898
training listings, five shuffled folds are reused across three algorithms and
four feature sets. Each pipeline learns median imputation, categorical mode
imputation, and one-hot categories using only its fold's training partition.
Unknown validation categories are ignored by the encoder.

The fixed-setting 12-configuration comparison isolates feature additions within
each algorithm. Randomized searches separately compare 12 parameter candidates
for each tree algorithm and feature group, selecting by mean validation MAE.
RMSE describes sensitivity to large misses; R2 describes explained variation.
Fold standard deviations describe variation, not independent confidence intervals.

The selected configuration is refitted on all training listings. Its final
holdout score is explicitly exploratory because earlier model comparisons used
the same test set. Neither selection CV nor the reused holdout is presented as
an unbiased confirmatory performance estimate. Feature improvements are
predictive associations, not causal effects.

## Presentation speaking notes

1. Explain the split before presenting any model scores: the test portion was
   already inspected, so honest labeling matters more than calling it untouched.
2. Show how each fold fits a fresh preprocessing pipeline; fitting imputation or
   encoding on all rows would let validation information enter model training.
3. Explain why identical folds make feature comparisons more interpretable.
4. Separate fixed-setting feature ablations from hyperparameter selection.
5. Explain the MAE optimization target and modest search budget. Report measured
   runtime and software versions from the completed run, never estimates.
6. Explain that incremental amenity percentage uses B+L MAE as its denominator.

Populate numerical findings only from completed experiment outputs.
