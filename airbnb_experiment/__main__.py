"""Run with python -m airbnb_experiment; outputs never replace preliminary results."""
import json
import hashlib
import platform
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits
from .data import load_and_clean, engineer_features

SEED = 42
WARNING = 'Previously used for exploratory model comparison; not independent confirmatory evidence.'
SCORING = {'MAE': 'neg_mean_absolute_error', 'RMSE': 'neg_root_mean_squared_error', 'R2': 'r2'}
SPACES = {
    'RF': {'n_estimators': [120,240,400], 'max_depth': [None,10,20], 'min_samples_leaf': [1,2,4], 'max_features': [.7,1.]},
    'XGB': {'n_estimators': [180,300,450], 'max_depth': [3,5,7], 'learning_rate': [.03,.06,.1], 'subsample': [.8,.9,1.], 'colsample_bytree': [.8,.9,1.], 'min_child_weight': [1,5], 'reg_lambda': [1,5]},
}

def make_pipeline(model, spec, params=None):
    nums, cats = spec
    estimators = {'LR': LinearRegression(), 'RF': RandomForestRegressor(n_estimators=120,min_samples_leaf=2,n_jobs=1,random_state=SEED), 'XGB': XGBRegressor(n_estimators=180,max_depth=5,learning_rate=.06,subsample=.9,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=1,random_state=SEED)}
    estimator = estimators[model].set_params(**(params or {}))
    return Pipeline([('preprocess', ColumnTransformer([('numeric',SimpleImputer(strategy='median'),nums),('categorical',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cats)])),('regressor',estimator)])

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['full', 'verify', 'compare'], default='full',
                        help='full trains; verify checks saved artifacts; compare derives paired gains without training')
    parser.add_argument('--data',default='data/listings.csv')
    parser.add_argument('--output',default='results/final_experiment')
    args = parser.parse_args()
    if args.stage == 'verify':
        from .verify import verify
        print(json.dumps(verify(args.output, args.data), indent=2))
        return
    if args.stage == 'compare':
        from .compare import write_comparisons
        write_comparisons(args.output)
        return
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'final_evaluation.csv').exists():
        raise RuntimeError('Choose a fresh output directory; completed runs are immutable.')
    start = time.perf_counter()
    frame, filtering = load_and_clean(args.data)
    assert len(frame)==7373
    frame, original_groups = engineer_features(frame)
    names = ['Baseline','Baseline + location','Baseline + amenities','Baseline + location + amenities']
    groups = dict(zip(['B','B+L','B+A','B+L+A'],[original_groups[n] for n in names]))
    columns = {k:set(n+c) for k,(n,c) in groups.items()}
    assert columns['B'] < columns['B+L'] < columns['B+L+A']
    assert columns['B'] < columns['B+A'] < columns['B+L+A']
    assert columns['B+L'] | columns['B+A'] == columns['B+L+A']
    train,test = train_test_split(frame.index.to_numpy(),test_size=.2,random_state=SEED)
    assert len(train)==5898 and len(test)==1475 and not set(train)&set(test)
    folds=list(KFold(5,shuffle=True,random_state=SEED).split(train))
    assignment=np.zeros(len(train),dtype=int)
    for i,(a,b) in enumerate(folds):
        assert not set(a)&set(b)
        assignment[b]=i+1
    pd.DataFrame({'row_index':train,'partition':'train','fold':assignment}).to_csv(out/'train_manifest.csv',index=False)
    pd.DataFrame({'row_index':test,'partition':'test'}).to_csv(out/'test_manifest.csv',index=False)
    filtering.to_csv(out/'filtering_log.csv',index=False)
    y=frame.loc[train,'price']
    rows=[]; candidates=[]; tuning=[]
    for group,spec in groups.items():
        X=frame.loc[train,spec[0]+spec[1]]
        for model in ['LR','RF','XGB']:
            print(group,model,flush=True)
            pipe=make_pipeline(model,spec)
            scores=cross_validate(pipe,X,y,cv=folds,scoring=SCORING,error_score='raise',return_estimator=True)
            for i,(_,valid) in enumerate(folds):
                pred=scores['estimator'][i].predict(X.iloc[valid])
                assert np.isfinite(pred).all()
                assert np.isclose(mean_absolute_error(y.iloc[valid],pred),-scores['test_MAE'][i])
                rows.append({'feature_group':group,'model':model,'fold':i+1,**{m:float(scores['test_'+m][i])*(-1 if m!='R2' else 1) for m in SCORING}})
            candidates.append((float(-scores['test_MAE'].mean()),float(-scores['test_RMSE'].mean()),len(columns[group]),group,model,{}))
            if model in SPACES:
                search=RandomizedSearchCV(pipe,{'regressor__'+k:v for k,v in SPACES[model].items()},n_iter=12,scoring=SCORING,refit=False,cv=folds,random_state=SEED,n_jobs=2,error_score='raise')
                search.fit(X,y)
                for j,p in enumerate(search.cv_results_['params']):
                    record={'feature_group':group,'model':model,'candidate':j,'params':json.dumps(p)}
                    for k,v in search.cv_results_.items():
                        if k!='params' and not k.startswith('param_'):
                            record[k]=v[j]
                    tuning.append(record)
                    candidates.append((-float(record['mean_test_MAE']),-float(record['mean_test_RMSE']),len(columns[group]),group,model,{k.removeprefix('regressor__'):v for k,v in p.items()}))
            pd.DataFrame(rows).to_csv(out/'cv_fold_results.csv',index=False)
            pd.DataFrame(tuning).to_csv(out/'tuning_results.csv',index=False)
    results=pd.DataFrame(rows)
    assert len(results)==60 and len(tuning)==96
    summary=results.groupby(['feature_group','model'])[['MAE','RMSE','R2']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.to_csv(out/'cv_summary.csv')
    winner=sorted(candidates,key=lambda c:(*c[:5],json.dumps(c[5],sort_keys=True)))[0]
    mae,rmse,_,group,model,params=winner
    selected={'feature_group':group,'model':model,'params':params,'seed':SEED,'cv_MAE':mae,'cv_RMSE':rmse,'warning':WARNING}
    (out/'selected_model_params.json').write_text(json.dumps(selected,indent=2))
    spec=groups[group]; features=spec[0]+spec[1]
    final=make_pipeline(model,spec,params).fit(frame.loc[train,features],y)
    pred=final.predict(frame.loc[test,features]); actual=frame.loc[test,'price']
    assert np.isfinite(pred).all()
    pd.DataFrame({'row_index':test,'actual':actual.to_numpy(),'prediction':pred}).to_csv(out/'final_predictions.csv',index=False)
    pd.DataFrame([{'model':model,'feature_group':group,'MAE':mean_absolute_error(actual,pred),'RMSE':np.sqrt(mean_squared_error(actual,pred)),'R2':r2_score(actual,pred),'warning':WARNING}]).to_csv(out/'final_evaluation.csv',index=False)
    packages={p:version(p) for p in ['numpy','pandas','scikit-learn','scipy','xgboost','joblib','threadpoolctl']}
    (out/'requirements.txt').write_text(''.join(f'{p}=={v}\n' for p,v in packages.items()))
    (out/'metadata.json').write_text(json.dumps({'python':platform.python_version(),'packages':packages,'seed':SEED,'seconds':time.perf_counter()-start,'data_sha256':hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),'search_spaces':SPACES},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
