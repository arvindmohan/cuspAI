import numpy as np
import pandas as pd
from climate import classify,stats
from study import splits,predict,scores


def test_thresholds():
    t=np.repeat([[18],[10],[0],[22],[17]],12,axis=1)
    p=np.full_like(t,100)
    p[3]=0
    assert list(classify(np.c_[t,p],np.zeros(5)))==['Af','ET','EF','BWh','Cfb']


def test_warmer_half_overrides_latitude():
    t=np.full((2,12),20.)
    t[:,3:9]=12
    p=np.full_like(t,80)
    p[:,3:9]=5
    x=np.c_[t,p]
    assert list(stats(x,[2,-2])['summer'])==[480,480]
    assert list(classify(x,[2,-2]))==['BSk','BSk']
    p[p==80]=110
    x=np.c_[t,p]
    assert list(classify(x,[2,-2]))==['Cwb','Cwb']


def test_holdout_and_metrics():
    d=pd.DataFrame(dict(lat=[0]*6,lon=[0,.1,10,20,30,40],fold=[0,1,0,1,0,1],block=range(6)))
    folds=list(splits(d,'fold'))
    assert 1 not in folds[0][1] and 0 not in folds[1][1]
    assert sorted(np.concatenate([f[2] for f in folds]))==list(range(6))
    x=d[['lon']].to_numpy()
    y=np.tile(x,(1,24))
    assert np.isfinite(predict(x,y,folds,'ridge')).all()
    result=next(scores(d,y,y,'fold'))
    assert result[:4]==('global','t01','r2',1.)


def test_cluster_agreement(tmp_path):
    from study import cluster
    rng=np.random.default_rng(12)
    x=rng.normal(size=(300,24))
    d=pd.DataFrame(dict(id=range(300),lon=0,lat=1,block=np.arange(300)//10))
    cluster(d,{'observed':x,'ridge':x.copy()},np.where(x[:,0]>0,'Af','ET'),tmp_path)
    scores=pd.read_csv(tmp_path/'agreement.csv').set_index('partition')
    assert scores.loc['km-5-ridge','vs_observed']==1
    assert pd.read_csv(tmp_path/'overlap-km-5-ridge.csv',index_col=0).values.sum()==len(d)


def test_cache(tmp_path):
    from ae_cache import cached_cells,BANDS
    calls=[]
    def fetch(batch):
        calls.extend(batch.x)
        return pd.DataFrame({k:batch.x for k in BANDS}).assign(id=batch.id)
    def load(xs,year=2022):
        return cached_cells(pd.DataFrame(dict(x=xs,y=0,id=range(len(xs)))),
                            tmp_path/'cells.sqlite',dict(year=year),fetch)
    load([1,2])
    assert list(load([2,1]).A00)==[2,1]
    load([1,3])
    load([1],2023)
    assert calls==[1,2,3,1]
