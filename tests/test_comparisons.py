import pandas as pd
import pytest
from airbnb_experiment.compare import ablations
from airbnb_experiment.verify import selection_key


def fixture():
    return pd.DataFrame([dict(model='LR', feature_group=g, fold=f, MAE=v)
        for g,v in [('B',100),('B+L',80),('B+A',90),('B+L+A',70)] for f in range(1,6)])


def test_comparison_denominators():
    results, interactions = ablations(fixture())
    assert results.improvement.tolist() == [20,10,10,20]
    assert results.percent_improvement.tolist() == pytest.approx([20,10,12.5,100*20/90])
    assert results.paired_sd.eq(0).all()
    assert results.improved_folds.eq(5).all()
    assert interactions['mean'].iloc[0] == 0


@pytest.mark.parametrize('bad', ['duplicate','missing'])
def test_bad_folds(bad):
    data = fixture()
    data = pd.concat([data,data.iloc[:1]]) if bad=='duplicate' else data.iloc[1:]
    with pytest.raises(ValueError):
        ablations(data)


def test_ties():
    a=(1,2,10,'B','LR',{'x':1})
    b=(1,2,10,'B','LR',{'x':2})
    assert min([a,b],key=selection_key) == min([b,a],key=selection_key) == a
