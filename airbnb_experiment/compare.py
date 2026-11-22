"""Generate paired feature gains from completed fixed-setting CV results."""
from pathlib import Path
import pandas as pd

def ablations(folds):
    if folds.duplicated(['model', 'feature_group', 'fold']).any():
        raise ValueError('Duplicate fold keys')
    rows, interactions = [], []
    for model, data in folds.groupby('model'):
        wide = data.pivot(index='fold', columns='feature_group', values='MAE').sort_index()
        if list(wide.index) != [1,2,3,4,5] or wide.isna().any().any():
            raise ValueError('Expected five complete matched folds')
        for before, after in [('B','B+L'),('B','B+A'),('B+L','B+L+A'),('B+A','B+L+A')]:
            gain = wide[before] - wide[after]
            rows.append(dict(model=model, before=before, after=after,
                original_mean_MAE=wide[before].mean(), new_mean_MAE=wide[after].mean(),
                improvement=gain.mean(), percent_improvement=100*gain.mean()/wide[before].mean(),
                paired_mean=gain.mean(), paired_sd=gain.std(ddof=1), improved_folds=int((gain>0).sum()),
                **{f'fold_{i}_improvement': gain.loc[i] for i in range(1,6)}))
        contrast = wide['B+L'] + wide['B+A'] - wide['B'] - wide['B+L+A']
        interactions.append(dict(model=model, mean=contrast.mean(), sd=contrast.std(ddof=1),
            **{f'fold_{i}': contrast.loc[i] for i in range(1,6)}))
    return pd.DataFrame(rows), pd.DataFrame(interactions)

def write_comparisons(directory):
    directory=Path(directory)
    folds=pd.read_csv(directory/'cv_fold_results.csv')
    summary, interactions = ablations(folds)
    summary.to_csv(directory/'feature_ablation.csv', index=False)
    interactions.to_csv(directory/'feature_interactions.csv', index=False)
    rows=[]
    for model, data in folds.groupby('model'):
        for before,after in [('B','B+L'),('B','B+A'),('B+L','B+L+A'),('B+A','B+L+A')]:
            a=data[data.feature_group==before].set_index('fold')
            b=data[data.feature_group==after].set_index('fold')
            for fold in a.index:
                for metric in ['MAE','RMSE','R2']:
                    gain=(a.loc[fold,metric]-b.loc[fold,metric])*(1 if metric!='R2' else -1)
                    rows.append(dict(model=model,before=before,after=after,fold=fold,metric=metric,improvement=gain,percent_relative_to_before=100*gain/a.loc[fold,metric] if metric!='R2' else None))
    pd.DataFrame(rows).to_csv(directory/'feature_improvements.csv',index=False)

if __name__=='__main__':
    write_comparisons('results/final_experiment')
