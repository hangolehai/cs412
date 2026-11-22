import numpy as np
import pandas as pd
from airbnb_experiment.data import load_and_clean, engineer_features
from airbnb_experiment.__main__ import make_pipeline

def test_snapshot():
    df, log = load_and_clean('data/listings.csv')
    assert log.Rows.tolist() == [8695,1243,0,10,69,7373]
    enriched, groups = engineer_features(df)
    assert enriched.index.equals(df.index)
    assert len(groups)==4
    assert all('price' not in n+c for n,c in groups.values())

def test_fold_local_preprocessing():
    train=pd.DataFrame({'n':[1.,3.,np.nan],'c':['a','a','b']})
    pipe=make_pipeline('LR',(['n'],['c'])).fit(train,[1.,2.,3.])
    prep=pipe.named_steps['preprocess']
    assert prep.named_transformers_['numeric'].statistics_[0]==2
    assert np.isfinite(pipe.predict(pd.DataFrame({'n':[1000.],'c':['unseen']}))).all()
    assert prep.named_transformers_['numeric'].statistics_[0]==2
