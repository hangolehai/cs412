"""Training-free consistency checks for saved experiment artifacts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from .data import load_and_clean, engineer_features


def verify(directory, data):
    out = Path(directory)
    read = lambda name: pd.read_csv(out / (name + '.csv'))
    frame, filtering = load_and_clean(data)
    frame, groups = engineer_features(frame)
    assert pd.read_csv(data, low_memory=False).shape == (8695, 90)
    feature_columns = {k:set(n+c) for k,(n,c) in groups.items()}
    base = feature_columns['Baseline']
    loc = feature_columns['Baseline + location']
    amen = feature_columns['Baseline + amenities']
    both = feature_columns['Baseline + location + amenities']
    assert base < loc < both and base < amen < both and loc | amen == both
    assert filtering.Rows.tolist() == [8695, 1243, 0, 10, 69, 7373]
    pd.testing.assert_frame_equal(filtering, read('filtering_log'))
    assert all('price' not in n + c for n, c in groups.values())
    train, test = train_test_split(frame.index.to_numpy(), test_size=.2, random_state=42)
    tm, sm = read('train_manifest'), read('test_manifest')
    assert len(train)==5898 and len(test)==1475
    assert not set(train)&set(test) and set(train)|set(test)==set(frame.index)
    assert tm.partition.eq('train').all() and sm.partition.eq('test').all()
    np.testing.assert_array_equal(tm.row_index, train)
    np.testing.assert_array_equal(sm.row_index, test)
    assignments = np.zeros(len(train), dtype=int)
    for i, (_, valid) in enumerate(KFold(5, shuffle=True, random_state=42).split(train)):
        assignments[valid] = i + 1
    np.testing.assert_array_equal(tm.fold, assignments)
    predictions = read('final_predictions')
    np.testing.assert_array_equal(predictions.row_index, test)
    np.testing.assert_allclose(predictions.actual, frame.loc[test, 'price'])
    actual, pred = predictions.actual.to_numpy(), predictions.prediction.to_numpy()
    assert np.isfinite(pred).all()
    errors = actual - pred
    metrics = dict(MAE=np.abs(errors).mean(), RMSE=np.sqrt((errors ** 2).mean()),
                   R2=1 - (errors ** 2).sum() / ((actual - actual.mean()) ** 2).sum())
    evaluation = read('final_evaluation')
    for name, value in metrics.items():
        # CSV contains shortest decimal representations of float32 XGBoost output.
        # Round-tripping those through float64 changes dollar metrics by < 1e-6.
        np.testing.assert_allclose(value, evaluation[name].iloc[0], rtol=0, atol=1e-6)
    folds = read('cv_fold_results')
    assert len(folds) == 60
    assert not folds.duplicated(['model', 'feature_group', 'fold']).any()
    assert set(zip(folds.model, folds.feature_group)) == {(m, g) for m in ['LR','RF','XGB'] for g in ['B','B+L','B+A','B+L+A']}
    for _, part in folds.groupby(['model', 'feature_group']):
        assert sorted(part.fold) == [1,2,3,4,5]
    summary = folds.groupby(['feature_group','model'])[['MAE','RMSE','R2']].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    saved = read('cv_summary').set_index(['feature_group','model']).sort_index()
    np.testing.assert_allclose(summary.sort_index(), saved, rtol=1e-9, atol=1e-8)
    tuning = read('tuning_results')
    assert len(tuning) == 96
    assert tuning.groupby(['model','feature_group']).size().eq(12).all()
    for _, part in tuning.groupby(['model','feature_group']):
        assert sorted(part.candidate) == list(range(12))
        assert part.params.map(lambda p: json.dumps(json.loads(p), sort_keys=True)).is_unique
        np.testing.assert_array_equal(part.mean_test_MAE.rank(method='min', ascending=False), part.rank_test_MAE)
        for metric in ['MAE','RMSE','R2']:
            scores = part[[f'split{i}_test_{metric}' for i in range(5)]]
            np.testing.assert_allclose(scores.mean(axis=1), part[f'mean_test_{metric}'])
            np.testing.assert_allclose(scores.std(axis=1, ddof=0), part[f'std_test_{metric}'])
    metadata = json.loads((out / 'metadata.json').read_text())
    assert metadata['data_sha256'] == hashlib.sha256(Path(data).read_bytes()).hexdigest()
    assert metadata['seed'] == 42
    assert metadata['seconds'] > 0 and metadata['python']
    required_packages = {'numpy','pandas','scikit-learn','scipy','xgboost','joblib','threadpoolctl'}
    assert required_packages <= metadata['packages'].keys()
    pins = dict(line.split('==') for line in (out/'requirements.txt').read_text().splitlines() if line)
    assert pins == metadata['packages']
    sizes = {'B':10, 'B+L':14, 'B+A':18, 'B+L+A':22}
    candidates = []
    for (group, model), row in summary.iterrows():
        candidates.append((row.MAE_mean, row.RMSE_mean, sizes[group], group, model, {}))
    assert set(zip(tuning.model, tuning.feature_group)) == {(m,g) for m in ['RF','XGB'] for g in sizes}
    for _, row in tuning.iterrows():
        params = {k.removeprefix('regressor__'):v for k,v in json.loads(row.params).items()}
        assert all(v in metadata['search_spaces'][row.model][k] for k,v in params.items())
        candidates.append((-row.mean_test_MAE, -row.mean_test_RMSE, sizes[row.feature_group], row.feature_group, row.model, params))
    winner = min(candidates, key=selection_key)
    selected = json.loads((out/'selected_model_params.json').read_text())
    assert selected['seed'] == 42
    assert (selected['feature_group'], selected['model'], selected['params']) == winner[3:]
    np.testing.assert_allclose([selected['cv_MAE'],selected['cv_RMSE']], winner[:2])
    assert evaluation.model.tolist() == [selected['model']]
    assert evaluation.feature_group.tolist() == [selected['feature_group']]
    return metrics


def selection_key(candidate):
    return (*candidate[:5], json.dumps(candidate[5], sort_keys=True))
