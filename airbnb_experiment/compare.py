"""Generate paired feature gains from completed fixed-setting CV results."""
from pathlib import Path
import pandas as pd

def write_comparisons(directory):
    directory=Path(directory)
    folds=pd.read_csv(directory/'cv_fold_results.csv')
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
