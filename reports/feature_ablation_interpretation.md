# Feature ablation interpretation

Positive gain means lower MAE. Percent uses each original mean MAE. SD is paired sample SD.

| Model | Comparison | Original | New | Gain | Percent | SD | Positive folds |
|---|---|---:|---:|---:|---:|---:|---:|
| LR | B to B+L | 101.07 | 95.87 | 5.20 | 5.14 | 0.98 | 5/5 |
| LR | B to B+A | 101.07 | 99.40 | 1.67 | 1.65 | 1.75 | 4/5 |
| LR | B+L to B+L+A | 95.87 | 94.85 | 1.02 | 1.07 | 1.36 | 4/5 |
| LR | B+A to B+L+A | 99.40 | 94.85 | 4.55 | 4.58 | 1.28 | 5/5 |
| RF | B to B+L | 91.90 | 81.10 | 10.80 | 11.75 | 2.14 | 5/5 |
| RF | B to B+A | 91.90 | 85.16 | 6.74 | 7.34 | 2.51 | 5/5 |
| RF | B+L to B+L+A | 81.10 | 78.34 | 2.76 | 3.40 | 1.10 | 5/5 |
| RF | B+A to B+L+A | 85.16 | 78.34 | 6.82 | 8.00 | 1.64 | 5/5 |
| XGB | B to B+L | 90.08 | 81.35 | 8.73 | 9.70 | 0.82 | 5/5 |
| XGB | B to B+A | 90.08 | 84.51 | 5.57 | 6.18 | 1.63 | 5/5 |
| XGB | B+L to B+L+A | 81.35 | 77.53 | 3.82 | 4.69 | 1.49 | 5/5 |
| XGB | B+A to B+L+A | 84.51 | 77.53 | 6.98 | 8.26 | 0.51 | 5/5 |

Location improves all five folds for all models, independently and after amenities. Amenities improve five folds for RF/XGB and four for LR, independently and after location. Tree models show larger gains. Amenities retain incremental value after location.

Interaction = MAE(B+L)+MAE(B+A)-MAE(B)-MAE(B+L+A). Means: LR -$0.645, RF -$3.982, XGB -$1.751. Negative values indicate diminishing combined gains on this error scale, not causal interactions. Fold values and sample SD are in feature_interactions.csv.

These descriptive results do not establish significance. Fold training sets overlap; positive means or five positive folds alone are insufficient evidence.
