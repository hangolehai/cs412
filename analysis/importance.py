"""Grouped and column permutation importance on out-of-fold validation rows."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits

from airbnb_experiment.__main__ import make_pipeline
from analysis.common import FIGURES_DIR, ROOT, load_frame, selected_model

OUT = ROOT / 'results' / 'analysis' / 'oof'


def permute(frame, columns, order):
    shuffled = frame.copy()
    shuffled.loc[:, columns] = frame.loc[:, columns].to_numpy()[order]
    return shuffled


def main():
    frame, groups, _ = load_frame()
    selected = selected_model()
    spec = groups['Baseline + location + amenities']
    features = spec[0] + spec[1]
    manifest = pd.read_csv(ROOT / 'results' / 'final_experiment' / 'train_manifest.csv')
    location = ['latitude', 'longitude', 'distance_to_chicago_center_km', 'neighbourhood_cleansed']
    amenities = [column for column in features if column.startswith('amenity_')]
    baseline = [column for column in features if column not in location and column not in amenities]
    units = [(column, [column]) for column in features] + [
        ('group:location', location), ('group:amenities', amenities), ('group:baseline', baseline),
    ]
    rng = np.random.default_rng(42)
    records = []
    with threadpool_limits(limits=1):
        for fold in range(1, 6):
            train_index = manifest.loc[manifest.fold != fold, 'row_index']
            valid_index = manifest.loc[manifest.fold == fold, 'row_index']
            model = make_pipeline('XGB', spec, selected['params'])
            model.fit(frame.loc[train_index, features], frame.loc[train_index, 'price'])
            valid = frame.loc[valid_index, features]
            actual = frame.loc[valid_index, 'price']
            base_mae = mean_absolute_error(actual, model.predict(valid))
            for repeat in range(10):
                order = rng.permutation(len(valid))
                for name, columns in units:
                    shuffled = permute(valid, columns, order)
                    increase = mean_absolute_error(actual, model.predict(shuffled)) - base_mae
                    records.append({'fold': fold, 'repeat': repeat, 'unit': name, 'mae_increase_usd': increase})
            print(f'fold {fold} base MAE {base_mae:.4f}', flush=True)
    scores = pd.DataFrame(records)
    summary = scores.groupby('unit').mae_increase_usd.agg(['mean', 'std', 'count']).reset_index()
    summary = summary.rename(columns={'mean': 'mean_mae_increase_usd', 'std': 'sd_mae_increase_usd', 'count': 'n_repeats'})
    columns = summary[~summary.unit.str.startswith('group:')].sort_values('mean_mae_increase_usd', ascending=False)
    grouped = summary[summary.unit.str.startswith('group:')].sort_values('mean_mae_increase_usd', ascending=False)
    columns.to_csv(OUT / 'permutation_importance_columns.csv', index=False)
    grouped.to_csv(OUT / 'permutation_importance_groups.csv', index=False)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    top = columns.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.unit, top.mean_mae_increase_usd, xerr=top.sd_mae_increase_usd, capsize=3)
    ax.set(xlabel='MAE increase when permuted (USD/night)', title='Out-of-fold permutation importance, top 15 columns')
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'permutation_importance_columns.png', dpi=160)
    plt.close(fig)

    shown = grouped.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(shown.unit.str.removeprefix('group:'), shown.mean_mae_increase_usd, xerr=shown.sd_mae_increase_usd, capsize=3)
    ax.set(xlabel='MAE increase when the group is permuted together (USD/night)',
           title='Out-of-fold grouped permutation importance')
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'permutation_importance_groups.png', dpi=160)
    plt.close(fig)
    print(grouped.round(3).to_string(index=False))
    print(columns.head(10).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
