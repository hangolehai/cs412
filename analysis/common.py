"""Shared loaders and metric helpers for Ha's analysis scripts."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from airbnb_experiment.data import engineer_features, load_and_clean

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'listings.csv'
FINAL_DIR = ROOT / 'results' / 'final_experiment'
ANALYSIS_DIR = ROOT / 'results' / 'analysis'
FIGURES_DIR = ANALYSIS_DIR / 'figures'

# Fixed before looking at errors. The last tier includes $1,500.
PRICE_TIERS = [
    ('$20–99', 20.0, 100.0),
    ('$100–199', 100.0, 200.0),
    ('$200–349', 200.0, 350.0),
    ('$350–599', 350.0, 600.0),
    ('$600–1,500', 600.0, 1500.0),
]


def load_frame():
    cleaned, filtering = load_and_clean(DATA_PATH)
    frame, groups = engineer_features(cleaned)
    return frame, groups, filtering


def read_final(name):
    return pd.read_csv(FINAL_DIR / f'{name}.csv')


def selected_model():
    return json.loads((FINAL_DIR / 'selected_model_params.json').read_text())


def price_tier(price):
    for name, low, high in PRICE_TIERS:
        if name == '$600–1,500':
            if low <= price <= high:
                return name
        elif low <= price < high:
            return name
    return 'unassigned'


def regression_metrics(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    error = actual - prediction
    total = ((actual - actual.mean()) ** 2).sum()
    return {
        'n': int(len(actual)),
        'MAE': float(np.abs(error).mean()),
        'RMSE': float(np.sqrt((error ** 2).mean())),
        'R2': float(1 - (error ** 2).sum() / total) if total else np.nan,
        'mean_signed_error': float(error.mean()),
        'median_absolute_error': float(np.median(np.abs(error))),
        'pct_underpredicted': float((error > 0).mean() * 100),
    }


def error_by(frame, column):
    rows = []
    for key, part in frame.groupby(column, dropna=False, sort=False):
        rows.append({column: key, **regression_metrics(part.actual, part.prediction)})
    return pd.DataFrame(rows)


def neighbourhood_errors(frame, min_n):
    counts = frame['neighbourhood_cleansed'].value_counts()
    keep = set(counts[counts >= min_n].index)
    labeled = frame.copy()
    other = f'Other (n<{min_n} each)'
    labeled['neighbourhood'] = labeled['neighbourhood_cleansed'].where(
        labeled['neighbourhood_cleansed'].isin(keep), other)
    table = error_by(labeled, 'neighbourhood')
    other_rows = table[table.neighbourhood.eq(other)]
    ranked = table[~table.neighbourhood.eq(other)].sort_values('MAE', ascending=False)
    return pd.concat([ranked, other_rows], ignore_index=True)


def save_error_figures(frame, prefix, title_prefix, tier_order):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    residual = frame.actual - frame.prediction

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(frame.actual, frame.prediction, s=12, alpha=0.35)
    limit = max(frame.actual.max(), frame.prediction.max())
    ax.plot([0, limit], [0, limit], color='black', linestyle='--', linewidth=1, label='Perfect prediction')
    ax.set(xlabel='Actual nightly price (USD)', ylabel='Predicted nightly price (USD)',
           title=f'{title_prefix}: actual versus predicted')
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f'{prefix}_actual_vs_predicted.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(residual, bins=40)
    ax.axvline(0, color='black', linestyle='--', linewidth=1)
    ax.set(xlabel='Residual = actual − predicted (USD/night)', ylabel='Listing count',
           title=f'{title_prefix}: residual distribution')
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f'{prefix}_residual_hist.png', dpi=160)
    plt.close(fig)

    tiers = error_by(frame, 'price_tier').set_index('price_tier').loc[tier_order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(tiers)), tiers.mean_signed_error)
    ax.axhline(0, color='black', linewidth=1)
    ax.set_xticks(range(len(tiers)), [f'{name}\n(n={int(tiers.loc[name, "n"])})' for name in tier_order])
    ax.set(ylabel='Mean signed error (USD/night)',
           title=f'{title_prefix}: underprediction by price tier')
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f'{prefix}_signed_error_by_tier.png', dpi=160)
    plt.close(fig)

    rooms = error_by(frame, 'room_type').sort_values('n', ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(rooms)), rooms.MAE)
    ax.set_xticks(range(len(rooms)), [f'{name}\n(n={int(n)})' for name, n in zip(rooms.room_type, rooms.n)])
    ax.set(ylabel='MAE (USD/night)', title=f'{title_prefix}: MAE by room type')
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f'{prefix}_mae_by_room_type.png', dpi=160)
    plt.close(fig)
