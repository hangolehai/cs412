"""Out-of-fold predictions for the validation-selected XGBoost model."""
import json
import platform
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits

from airbnb_experiment.__main__ import make_pipeline
from analysis.common import FIGURES_DIR, PRICE_TIERS, ROOT, load_frame, price_tier, save_error_figures, selected_model
from analysis.holdout_errors import write_tables

OUT = ROOT / 'results' / 'analysis' / 'oof'


def selected_fold_targets(selected):
    tuning = pd.read_csv(ROOT / 'results' / 'final_experiment' / 'tuning_results.csv')
    part = tuning[(tuning.model == 'XGB') & (tuning.feature_group == 'B+L+A')]
    wanted = {key: float(value) for key, value in selected['params'].items()}
    matches = []
    for _, row in part.iterrows():
        stored = {key.removeprefix('regressor__'): float(value) for key, value in json.loads(row.params).items()}
        if stored.keys() == wanted.keys() and all(np.isclose(stored[key], wanted[key]) for key in wanted):
            matches.append(row)
    if len(matches) != 1:
        raise SystemExit(f'Expected one saved tuning candidate for the selected parameters, found {len(matches)}.')
    row = matches[0]
    return [-float(row[f'split{fold}_test_MAE']) for fold in range(5)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    frame, groups, _ = load_frame()
    prediction_path = OUT / 'oof_predictions.csv'
    if prediction_path.exists():
        predictions = pd.read_csv(prediction_path)
        print('Using the out-of-fold predictions already saved in this directory.', flush=True)
    else:
        selected = selected_model()
        targets = selected_fold_targets(selected)
        spec = groups['Baseline + location + amenities']
        manifest = pd.read_csv(ROOT / 'results' / 'final_experiment' / 'train_manifest.csv')
        features = spec[0] + spec[1]
        rows = []
        with threadpool_limits(limits=1):
            for fold in range(1, 6):
                train_index = manifest.loc[manifest.fold != fold, 'row_index']
                valid_index = manifest.loc[manifest.fold == fold, 'row_index']
                model = make_pipeline('XGB', spec, selected['params'])
                model.fit(frame.loc[train_index, features], frame.loc[train_index, 'price'])
                prediction = model.predict(frame.loc[valid_index, features])
                actual = frame.loc[valid_index, 'price'].to_numpy()
                rows.append(pd.DataFrame({
                    'row_index': valid_index.to_numpy(), 'fold': fold,
                    'actual': actual, 'prediction': prediction,
                }))
                print(f'fold {fold} MAE {mean_absolute_error(actual, prediction):.6f} target {targets[fold - 1]:.6f}', flush=True)
        predictions = pd.concat(rows, ignore_index=True)
        predictions.to_csv(prediction_path, index=False)
    selected = selected_model()
    targets = selected_fold_targets(selected)
    fold_mae = predictions.groupby('fold').apply(
        lambda part: mean_absolute_error(part.actual, part.prediction), include_groups=False)
    differences = [abs(float(fold_mae.loc[fold]) - targets[fold - 1]) for fold in range(1, 6)]
    report = {
        'fold_mae': {str(fold): float(fold_mae.loc[fold]) for fold in range(1, 6)},
        'saved_fold_mae': {str(fold): targets[fold - 1] for fold in range(1, 6)},
        'max_absolute_difference': float(max(differences)),
        'mean_fold_mae': float(fold_mae.mean()),
        'reproduction_note': (
            'Same parameters, seed, and folds as the saved selected candidate. '
            'Fold MAE is not bit-identical to results/final_experiment/tuning_results.csv; '
            'tables below describe this local refit, not the original serialized predictions.'
        ),
    }
    merged = predictions.merge(frame.reset_index(names='row_index'), on='row_index', validate='one_to_one')
    merged['price_tier'] = merged.price.map(price_tier)
    write_tables(merged, OUT, min_neighbourhood_n=30, prefix='oof_')
    save_error_figures(merged, 'oof', 'Out-of-fold training predictions', [label for label, _, _ in PRICE_TIERS])
    report.update({
        'python': platform.python_version(),
        'packages': {name: version(name) for name in ['numpy', 'pandas', 'scikit-learn', 'xgboost']},
        'seconds': time.perf_counter() - started,
        'rows': int(len(predictions)),
        'note': 'Parameters were chosen on these same folds, so the OOF error has mild selection optimism.',
    })
    (OUT / 'run_info.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
