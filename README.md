# Airbnb Price Prediction Using Machine Learning
## Evaluating the Impact of Location and Amenities

**Research question:** How much do location and amenity features improve prediction accuracy for advertised nightly Airbnb listing prices in Chicago?

Start with the executed [final notebook](notebooks/02_final_analysis.ipynb). Viewing its saved results needs no training. The selected **XGBoost B+L+A** model has reused-holdout **MAE $77.32, RMSE $131.62, and R² 0.6264**. R² is the coefficient of determination, not Pearson R.

## Team

- **Viet Thai Nguyen:** validation, tuning, verification, integration, reproducibility.
- **Le Hai Ha Ngo:** data quality, error analysis, feature importance, robustness.
- **Le Gia Han Dang:** final report, literature review, presentation, documentation (team-reported contribution; final report/slides are not yet present in this checkout).

## Data and methodology

Source: [Inside Airbnb data downloads](https://insideairbnb.com/get-the-data/), Chicago September 2026 detailed listings snapshot (September 19–20). Download the detailed `listings.csv.gz`, not the summary CSV, and extract it to **`data/listings.csv`**. If that exact snapshot is unavailable, obtain the original from the team or request archived data from Inside Airbnb. Raw data is ignored and is **not included in Git**.

The expected uncompressed CSV has 8,695 rows and 90 columns, with SHA-256:

```text
b5e7d07466bb09494e3b4ab14b52469c0e6760c1d439ac48eb6b7d0af8510e8f
```

Removing missing/unparseable prices and retaining prices from $20 through $1,500 yields **7,373** listings: **5,898 training / 1,475 test**. The original split, shuffled five-fold training CV, estimator seeds, and search seed are 42. Numeric median/categorical mode imputation and one-hot encoding are fitted within folds.

Linear Regression, Random Forest, and XGBoost use four feature groups: B (property, capacity, review, host), B+L (coordinates, neighbourhood, downtown distance), B+A (seven amenity flags and count), and B+L+A. Fixed-setting comparisons isolate feature additions. RF/XGBoost tuning evaluates 12 candidates per algorithm/group (96 total); selection minimizes CV MAE with documented tie-breaks.

Fixed-setting XGBoost CV shows location reduces baseline MAE by $8.73 (9.70%); amenities added after location reduce it another $3.82 (4.69%). These are descriptive paired comparisons. [Detailed ablation findings](reports/feature_ablation_interpretation.md) and [analysis findings](reports/analysis_memo_for_writer.md) explain overlap, expensive-listing underprediction, permutation importance, and robustness.

## Repository

```text
README.md                       Primary entry point
requirements.txt                Recorded core + validated review dependencies
.gitignore
 airbnb_experiment/             Preprocessing, runner, verification, comparison
 analysis/                      Data audit, error, OOF, importance, robustness scripts
 notebooks/
   02_final_analysis.ipynb       Final saved-results notebook
   CS412_Airbnb_Cursor_Ready.ipynb  Preserved preliminary experiment
 results/
   final_experiment/            Authoritative CV, tuning, split, prediction artifacts
   analysis/                    Saved analysis tables and report figures
   *.csv, *.png                 Preserved preliminary results
 reports/                       Methodology, analysis and historical handoffs
 presentation/                  Delivery status; final slides still missing
 tests/                         Parser, parity, experiment and artifact checks
 data/listings.csv              Local input, ignored by Git
```

## Setup

Run commands from the repository root. The validated environment is **Python 3.12.13**. Use Python 3.12; do not silently upgrade recorded dependencies. Create a fresh environment:

Windows PowerShell:

```powershell
py -3.12 -m venv .venv-experiment
.\.venv-experiment\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3.12 -m venv .venv-experiment
source .venv-experiment/bin/activate
python -m pip install -r requirements.txt
```

If activation is unavailable, invoke `.venv-experiment/Scripts/python.exe` on Windows or `.venv-experiment/bin/python` on macOS/Linux directly. The core pins come from [the recorded environment](results/final_experiment/requirements.txt). Cross-platform numerical identity is not guaranteed; macOS XGBoost may require `brew install libomp`. These cleanup checks were run on Windows.

## Verify saved results

```bash
python -m pytest tests -q
python -m airbnb_experiment --stage verify
python -m airbnb_experiment --stage compare
```

Verification checks source hash, filtering, split/folds, CV aggregates, tuning records, selection and predictions. Compare regenerates only the three derived ablation/comparison CSVs. Decimal prediction serialization causes approximately 1e-7 dollar differences; the verifier allows 1e-6. Neither command trains models.

## Run the final notebook

Read [02_final_analysis.ipynb](notebooks/02_final_analysis.ipynb) directly, or install the optional Jupyter UI in the environment above:

```bash
python -m pip install jupyter
python -m ipykernel install --user --name cs412-airbnb --display-name "CS412 Airbnb"
python -m jupyter notebook
```

Choose **CS412 Airbnb**, then Restart Kernel and Run All Cells. Execution requires the exact dataset and saved outputs. It verifies results and displays CV, ablations, model selection, diagnostics, data quality, OOF importance and robustness without fitting models or overwriting experiment artifacts.

Keep the preliminary notebook as a reference. Running it trains preliminary models and overwrites preliminary outputs; use a separate checkout for that workflow.

## Optional reproduction of training

```bash
python -m airbnb_experiment --stage full --output results/my_experiment
python -m airbnb_experiment --stage verify --output results/my_experiment
python -m airbnb_experiment --stage compare --output results/my_experiment
```

Full tuning took about **77 minutes** in the recorded run and is unnecessary for viewing or verifying results. Always use a fresh output directory. Omitting `--stage` starts full training. No serialized trained model is included.

Analysis modules are runnable from the root as `python -m analysis.audit`, `analysis.holdout_errors`, `analysis.oof`, `analysis.importance`, and `analysis.robustness` (each with `python -m`). They write under `results/analysis/`; OOF, importance and robustness refit models. Use a separate checkout to reproduce these without replacing saved reference artifacts. Read the [analysis memo](reports/analysis_memo_for_writer.md) for local-refit differences.

## Limitations

- The holdout was previously explored; its scores are not independent confirmatory evidence.
- Selection CV and selected-model OOF results have model-selection optimism.
- Near-duplicate listings cross the split: 81 groups / 316 rows; no deduplication was applied.
- One city and one date do not establish future, new-host or new-city performance.
- Advertised nightly price is not transaction price or revenue; filtering changes the population.
- Predictive importance and correlation do not imply causation or statistical significance.
- Local robustness/OOF refits differ slightly from original scores and do not replace the selected model or saved experiment.

## Documentation and submission deliverables

- [Validation methodology](reports/validation_methods.md), [preprocessing parity](reports/preprocessing_parity.md), [data-quality audit](reports/data_quality_audit.md).
- [Detailed artifact/provenance notes](README_reproducibility.md).
- [Final report status](reports/submission_status.md): final report and literature-review document have not been supplied in Git.
- [Presentation status](presentation/STATUS.md): final slides have not been supplied in Git.

The status links resolve to delivery notes, not to finished report/slides. Add the actual deliverables and replace these links before submission.
