"""Raw-versus-log and price-cap sensitivity. Not used for model selection."""
import time

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits

from airbnb_experiment.__main__ import SEED, make_pipeline
from airbnb_experiment.data import engineer_features
from analysis.common import DATA_PATH, ROOT, load_frame

OUT = ROOT / 'results' / 'analysis' / 'robustness'
LABEL = 'Robustness analysis — not used for model selection.'


def score(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return {
        'MAE': mean_absolute_error(actual, prediction),
        'RMSE': float(np.sqrt(mean_squared_error(actual, prediction))),
        'R2': r2_score(actual, prediction),
        'mean_signed_error': float((actual - prediction).mean()),
        'n_scored': int(len(actual)),
    }


def cv_rows(frame, groups, model_name, group_name, target, folds, train_index):
    spec = groups[group_name]
    features = spec[0] + spec[1]
    rows = []
    for fold, (_, valid_position) in enumerate(folds, start=1):
        valid_index = train_index[valid_position]
        train_position = np.setdiff1d(np.arange(len(train_index)), valid_position)
        fit_index = train_index[train_position]
        estimator = make_pipeline(model_name, spec)
        if target == 'log_price':
            estimator = TransformedTargetRegressor(regressor=estimator, func=np.log, inverse_func=np.exp)
        estimator.fit(frame.loc[fit_index, features], frame.loc[fit_index, 'price'])
        prediction = estimator.predict(frame.loc[valid_index, features])
        actual = frame.loc[valid_index, 'price']
        rows.append({
            'model': model_name, 'feature_group': group_name, 'target': target, 'fold': fold,
            'population': 'retained_$20_to_$1500', 'score_population': 'all_validation',
            'label': LABEL, **score(actual, prediction),
        })
        print(model_name, target, fold, round(rows[-1]['MAE'], 3), flush=True)
    return rows


def capped_frame(raw, cap):
    price = pd.to_numeric(raw['price'].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')
    keep = price.ge(20) if cap is None else price.between(20, cap)
    sample = raw.loc[keep].copy()
    sample['price'] = price.loc[keep]
    frame, groups = engineer_features(sample)
    return frame, groups


def cap_rows(frame, groups, cap_label, n_retained):
    train_index, _ = train_test_split(frame.index.to_numpy(), test_size=0.2, random_state=SEED)
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(train_index))
    spec = groups['Baseline + location + amenities']
    features = spec[0] + spec[1]
    rows = []
    for target in ('raw_price', 'log_price'):
        for fold, (_, valid_position) in enumerate(folds, start=1):
            valid_index = train_index[valid_position]
            fit_index = train_index[np.setdiff1d(np.arange(len(train_index)), valid_position)]
            estimator = make_pipeline('XGB', spec)
            if target == 'log_price':
                estimator = TransformedTargetRegressor(regressor=estimator, func=np.log, inverse_func=np.exp)
            estimator.fit(frame.loc[fit_index, features], frame.loc[fit_index, 'price'])
            prediction = pd.Series(estimator.predict(frame.loc[valid_index, features]), index=valid_index)
            actual = frame.loc[valid_index, 'price']
            populations = [('all_validation', actual.index)]
            if cap_label in ('3000', 'none'):
                populations.append(('validation_price_le_1500', actual.index[actual.le(1500)]))
            for population, index in populations:
                rows.append({
                    'cap': cap_label, 'target': target, 'fold': fold,
                    'n_retained': n_retained, 'n_train': int(len(train_index)),
                    'score_population': population, 'label': LABEL,
                    **score(actual.loc[index], prediction.loc[index]),
                })
        print(cap_label, target, 'done', flush=True)
    return rows


def main():
    if (OUT / 'robustness_results.csv').exists():
        raise SystemExit('Robustness outputs already exist. Refusing to overwrite them.')
    OUT.mkdir(parents=True)
    started = time.perf_counter()
    frame, groups, _ = load_frame()
    manifest = pd.read_csv(ROOT / 'results' / 'final_experiment' / 'train_manifest.csv')
    train_index = manifest.row_index.to_numpy()
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(train_index))
    rows = []
    with threadpool_limits(limits=1):
        for model_name in ('LR', 'RF', 'XGB'):
            for target in ('raw_price', 'log_price'):
                rows.extend(cv_rows(frame, groups, model_name, 'Baseline + location + amenities', target, folds, train_index))
        pd.DataFrame(rows).to_csv(OUT / 'robustness_results.csv', index=False)
        raw = pd.read_csv(DATA_PATH, low_memory=False)
        cap_output = []
        for cap in (1000, 1500, 3000, None):
            sample, sample_groups = capped_frame(raw, cap)
            if cap == 1500 and len(sample) != 7373:
                raise SystemExit(f'Reference cap did not reproduce 7,373 rows ({len(sample)}).')
            cap_output.extend(cap_rows(sample, sample_groups, 'none' if cap is None else str(cap), len(sample)))
            pd.DataFrame(cap_output).to_csv(OUT / 'cutoff_sensitivity.csv', index=False)
    print(f'finished in {time.perf_counter() - started:.1f}s')


if __name__ == '__main__':
    main()
