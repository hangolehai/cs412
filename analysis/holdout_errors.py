"""Descriptive error tables for the saved reused-holdout predictions. No training."""
import json

import numpy as np
import pandas as pd

from analysis.common import (
    FIGURES_DIR, PRICE_TIERS, ROOT, error_by, load_frame, neighbourhood_errors,
    price_tier, read_final, regression_metrics, save_error_figures,
)

OUT = ROOT / 'results' / 'analysis' / 'holdout'


def prepare(predictions, frame):
    merged = predictions.merge(
        frame.reset_index(names='row_index'), on='row_index', validate='one_to_one')
    if len(merged) != 1475 or not np.allclose(merged.actual, merged.price):
        raise SystemExit('Holdout predictions do not align with the cleaned prices.')
    evaluation = read_final('final_evaluation').iloc[0]
    recomputed = regression_metrics(merged.actual, merged.prediction)
    for name in ('MAE', 'RMSE', 'R2'):
        if abs(recomputed[name] - evaluation[name]) > 1e-6:
            raise SystemExit(f'{name} disagrees with final_evaluation.csv: {recomputed[name]} vs {evaluation[name]}')
    merged['price_tier'] = merged.price.map(price_tier)
    if (merged.price_tier == 'unassigned').any():
        raise SystemExit('A retained price fell outside the prespecified tiers.')
    return merged, recomputed


def write_tables(merged, directory, min_neighbourhood_n, prefix=''):
    directory.mkdir(parents=True, exist_ok=True)
    name = f'{prefix}error_by_' if prefix else 'error_by_'
    tiers = error_by(merged, 'price_tier')
    order = [label for label, _, _ in PRICE_TIERS]
    tiers = tiers.set_index('price_tier').loc[order].reset_index()
    tiers.to_csv(directory / f'{name}price_tier.csv', index=False)
    error_by(merged, 'room_type').sort_values('n', ascending=False).to_csv(
        directory / f'{name}room_type.csv', index=False)
    neighbourhood_errors(merged, min_neighbourhood_n).to_csv(
        directory / f'{name}neighbourhood.csv', index=False)
    return tiers


def main():
    frame, _, _ = load_frame()
    predictions = read_final('final_predictions')
    merged, recomputed = prepare(predictions, frame)
    tiers = write_tables(merged, OUT, min_neighbourhood_n=20)
    expensive = merged[merged.price_tier.eq('$600–1,500')]
    rest = merged[~merged.price_tier.eq('$600–1,500')]
    contrast = pd.DataFrame([
        {'group': '$600–1,500', **regression_metrics(expensive.actual, expensive.prediction)},
        {'group': 'below $600', **regression_metrics(rest.actual, rest.prediction)},
    ])
    contrast.to_csv(OUT / 'expensive_listings.csv', index=False)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_error_figures(merged, 'holdout', 'Reused holdout — descriptive', [label for label, _, _ in PRICE_TIERS])
    (OUT / 'overall.json').write_text(json.dumps(recomputed, indent=2))
    print(contrast.round(3).to_string(index=False))
    print(tiers.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
