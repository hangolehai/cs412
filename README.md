# CS 412 — Airbnb Price Prediction

Predict Chicago Airbnb advertised nightly prices and measure how location and amenities improve Linear Regression, Random Forest, and XGBoost models.

**Start with the saved-results checks below. You do not need to retrain models to review this project.** Run every command from the repository root (the folder containing `airbnb_experiment`, `tests`, and this README).

## 1. Get the project and dataset

Install Git and Python 3.12. The recorded experiment used Python 3.12.13; exact numerical reproducibility across operating systems is not guaranteed.

Clone the repository, then check out the branch containing the completed validation work:

```text
git clone https://github.com/hangolehai/cs412.git
cd cs412
git switch validation
```

The maintainer must push `validation` before this checkout works for collaborators. If the work has been merged into `main`, use `main` instead. Existing collaborators can use their current checkout containing `airbnb_experiment` and `results/final_experiment`.

Obtain the **same detailed Inside Airbnb Chicago September 19–20, 2026 snapshot** from the project team. The dataset is intentionally excluded from Git. Extract `listings.csv.gz` if supplied and put the uncompressed file here:

```text
cs412/
  data/
    listings.csv
```

Do not use the summary listings file or a newer snapshot. The expected file has 8,695 rows and 90 columns. Its SHA-256 is:

```text
b5e7d07466bb09494e3b4ab14b52469c0e6760c1d439ac48eb6b7d0af8510e8f
```

The notebook and tests require this exact `data/listings.csv` path. Verification checks its hash; matching row counts alone are insufficient.

## 2. Set up Python

Use the recorded experiment dependencies for the core workflow. `pytest` is installed separately because it was not included in the run's package snapshot. These commands use the environment's Python directly, so activation is unnecessary.

### Windows — PowerShell

```powershell
py -3.12 -m venv .venv-experiment
.\.venv-experiment\Scripts\python.exe -m pip install --upgrade pip
.\.venv-experiment\Scripts\python.exe -m pip install -r results/final_experiment/requirements.txt
.\.venv-experiment\Scripts\python.exe -m pip install pytest
```

If `py` is unavailable, use `python` after checking `python --version` reports Python 3.12. Do not copy a virtual environment from another computer; create it locally.

### macOS — Terminal

With Python 3.12 installed:

```bash
python3.12 -m venv .venv-experiment
./.venv-experiment/bin/python -m pip install --upgrade pip
./.venv-experiment/bin/python -m pip install -r results/final_experiment/requirements.txt
./.venv-experiment/bin/python -m pip install pytest
```

If XGBoost reports a missing `libomp` library, install the OpenMP runtime using Homebrew, then retry:

```bash
brew install libomp
```

If a recorded package version cannot be installed on your platform, save the error and contact the Technical Lead. Do not silently replace the pinned versions and describe the environment as an exact reproduction.

## 3. Verify the saved experiment — no training

### Windows — PowerShell

```powershell
.\.venv-experiment\Scripts\python.exe -m airbnb_experiment --stage verify
.\.venv-experiment\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
.\.venv-experiment\Scripts\python.exe -m airbnb_experiment --stage compare
```

### macOS — Terminal

```bash
./.venv-experiment/bin/python -m airbnb_experiment --stage verify
./.venv-experiment/bin/python -m pytest tests -q -p no:cacheprovider
./.venv-experiment/bin/python -m airbnb_experiment --stage compare
```

Expected results:

- `verify` prints approximately MAE **77.31576556**, RMSE **131.62172774**, and R² **0.6264175153**, and exits successfully. It checks filtering, split/folds, CV aggregates, tuning records, selection, and the source hash.
- The current suite reports **8 passed**. It includes preprocessing parity against the notebook. The suite does not rerun the experiment; one existing test fits a tiny synthetic pipeline.
- `compare` writes `feature_ablation.csv`, `feature_interactions.csv`, and `feature_improvements.csv` inside `results/final_experiment/`. Successful execution may print nothing. It replaces these derived comparison files, not the original CV scores or predictions.

The recorded final evaluation differs from decimal-CSV recomputation by about 1e-7 dollars due to float32 serialization; this is within the verifier's 1e-6 tolerance. R² is the coefficient of determination, not Pearson correlation.

## 4. Optional: rerun the complete experiment

This performs fixed-setting five-fold CV, hyperparameter search, model selection, and final evaluation. **Always choose a fresh output directory.** The recorded run took about 76.8 minutes; your runtime may differ substantially.

Windows:

```powershell
.\.venv-experiment\Scripts\python.exe -m airbnb_experiment --stage full --output results/my_experiment
```

macOS:

```bash
./.venv-experiment/bin/python -m airbnb_experiment --stage full --output results/my_experiment
```

After completion, run `--stage verify --output results/my_experiment` and `--stage compare --output results/my_experiment` using the same Python command. The pytest suite checks the reference `results/final_experiment` directory.

Supported stages are `verify`, `compare`, and `full`. Omitting `--stage` starts the full workflow. Use `--help` to inspect options. Completed runs cannot be overwritten. If a run fails partway through, keep its outputs for diagnosis and choose another fresh directory for a retry.

## 5. Read and run the final research notebook

Start with [02_final_analysis.ipynb](notebooks/02_final_analysis.ipynb), the executed presentation of the verified experiments. Its eleven sections cover preprocessing, all twelve fixed configurations, paired feature ablations, tuning, reused-holdout evaluation, prediction diagnostics, limitations, and reproducibility. All 21 cells executed successfully; the original notebook and final experiment artifacts remained unchanged. Reading saved outputs requires no execution.

Install notebook extras in the same environment:

Windows:

```powershell
.\.venv-experiment\Scripts\python.exe -m pip install matplotlib jupyter ipykernel nbformat nbclient
.\.venv-experiment\Scripts\python.exe -m ipykernel install --user --name cs412-airbnb --display-name "CS412 Airbnb"
.\.venv-experiment\Scripts\python.exe -m jupyter notebook
```

macOS:

```bash
./.venv-experiment/bin/python -m pip install matplotlib jupyter ipykernel nbformat nbclient
./.venv-experiment/bin/python -m ipykernel install --user --name cs412-airbnb --display-name "CS412 Airbnb"
./.venv-experiment/bin/python -m jupyter notebook
```

Open `notebooks/02_final_analysis.ipynb`, choose the **CS412 Airbnb** kernel, and use **Restart Kernel and Run All Cells**. The exact dataset and saved outputs are required. This notebook imports shared preprocessing, verifies artifacts, and produces inline plots without training or writing experiment results. Ha’s additional analysis remains explicitly pending in section 10. Residuals are defined as **actual minus predicted**.

For preliminary exploration only, open `notebooks/CS412_Airbnb_Cursor_Ready.ipynb` and choose the **CS412 Airbnb** kernel. Reading saved notebook outputs requires no execution. Before running cells, save a separate notebook copy: execution trains preliminary models and writes files under `results/`, potentially replacing preliminary figures and tables. Preserve the original notebook and results for comparison.

## 6. Find and interpret the outputs

- `results/final_experiment/cv_summary.csv`: twelve fixed-setting configurations; metric means and sample SD.
- `cv_fold_results.csv`: the 60 individual fixed-setting fold evaluations.
- `tuning_results.csv`: 96 search candidates; negative MAE/RMSE scores and population SD follow sklearn conventions.
- `selected_model_params.json`: selected configuration and tuning parameters.
- `final_evaluation.csv` and `final_predictions.csv`: reused-holdout metrics and row-level predictions.
- `train_manifest.csv` and `test_manifest.csv`: raw CSV row indices, split order, and training-fold assignments.
- `filtering_log.csv`, `metadata.json`, `requirements.txt`: exclusions, source hash, run settings, recorded software versions, and runtime.
- `feature_ablation.csv` and `feature_interactions.csv`: paired fixed-setting feature comparisons.
- `verification_provenance.json`: current audit hashes, not a historical run timestamp.

No serialized trained model is included. See [the analysis handoff](reports/handoff_to_analysis.md) if a single selected-model refit is needed.

## 7. Research notes and team documentation

The holdout was used in preliminary comparisons, so final scores are **reused-holdout evaluation**, not independent confirmatory evidence. Selection CV can be optimistic. Fixed-setting feature gains are descriptive predictive associations, not causal effects or proof of statistical significance.

- [Detailed reproducibility notes](README_reproducibility.md)
- [Validation methodology](reports/validation_methods.md)
- [Notebook preprocessing parity](reports/preprocessing_parity.md)
- [Feature-ablation findings](reports/feature_ablation_interpretation.md)
- [Ha: analysis handoff](reports/handoff_to_analysis.md)
- [Han: report-writing handoff](reports/handoff_to_writer.md)

## Troubleshooting

- **File not found:** confirm you are in the repository root and the dataset is `data/listings.csv`, not a nested folder or `.csv.gz` file.
- **Dataset hash mismatch:** obtain the original snapshot; do not disable the check to validate a different dataset.
- **No module named ...:** install dependencies with the same environment Python used to run the command.
- **Parity test fails:** preserve the error and check notebook/preprocessing changes before editing either version.
- **Completed runs are immutable:** supply a new `--output` directory for training.
- **macOS XGBoost library error:** check the OpenMP runtime installation described above.

Windows verification was executed during the project audit. macOS commands follow the same Python module interfaces, but were not executed on a Mac during that audit.
