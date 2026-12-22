"""Regression tests. All fixtures are offline. One optional real-data replay."""
from pathlib import Path
import os
import re
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score
from ae_cache import BANDS,cached_cells
from climate import MONTHS,classify
from collect import describe_references
from collect_gee import coverage_rows
from constrained import fit
from provenance import digest
from study import cluster_features,splits
from packages import verify


def test_coverage_absent_vs_empty(tmp_path):
    cells=pd.DataFrame(dict(id=['wet','partial','absent','invalid','land'],x=range(5),y=1))
    def fetch(batch):
        pairs=[(0,0),(.5,.25),(None,None),(.2,.4),(.5,0)]
        return coverage_rows([{'properties':{**dict.fromkeys(BANDS[:-1],0.1),
                'id':row.id,'land_fraction':pairs[row.x][0],'valid_fraction':pairs[row.x][1]}}
                for row in batch.itertuples()])
    cache=tmp_path/'cache.db'
    result=cached_cells(cells,cache,{},fetch)
    np.testing.assert_allclose(result.coverage,[0,.5,np.nan,np.nan,0],equal_nan=True)
    def recover(batch):
        assert batch.id.tolist()==['absent','invalid']
        return pd.DataFrame([dict.fromkeys(BANDS,.5)]*2).assign(id=batch.id.values)
    assert cached_cells(cells,cache,{},recover).coverage.notna().all()


def test_prepared_description():
    custom={'period':'1981–2010','name':'custom reference','temperature':'°C'}
    text=describe_references(dict(prepared='local',prepared_provenance=custom))
    assert all(v in text for v in custom.values()) and 'WorldClim' not in text
    assert '1970–2000' in describe_references({})


def test_subset_scaling_and_southern_rotation():
    x=np.arange(96,dtype=float).reshape(4,24)
    idx=np.array([True,True,True,False])
    z=cluster_features(x,[1,-1,1,1],'observed',idx)
    x[-1]*=1e6
    modified=cluster_features(x,[1,-1,1,1],'observed',idx)
    np.testing.assert_allclose(z[idx],modified[idx])
    expected=x[:3].copy()
    expected[1]=np.roll(x[1].reshape(2,12),6,axis=1).ravel()
    np.testing.assert_allclose(z[idx],(expected-expected.mean(0))/expected.std(0))
    ae=cluster_features(x,[1]*4,'AE',idx)
    np.testing.assert_allclose(np.linalg.norm(ae,axis=1),1)


def test_nonnegative_methods_and_scale():
    x=np.linspace(-.5,.7,50).reshape(-1,1)
    y=300*np.maximum(x[:,0],0)
    for name in ('ridge','train','ball'):
        w,b=fit(x,y,name)
        if name=='ridge':
            assert min(x@w+b)<0
        else:
            assert min(x@w+b)>=-1e-6
            if name=='ball':
                assert b>=np.linalg.norm(w)-1e-6
            w2,b2=fit(x,10*y,name)
            np.testing.assert_allclose(np.r_[w,b]*10,np.r_[w2,b2],rtol=1e-5)


def test_dateline_buffer():
    d=pd.DataFrame(dict(lat=0,lon=[179.9,-179.9,60,-50],continent=['A','B','A','B']))
    a,b=list(splits(d,'continent'))
    assert a[1].tolist()==[3] and b[1].tolist()==[2]


def check_report(out,release):
    html=(out/'index.html').read_text()
    assert html.count('<img')==7 and 'H6 incomplete' not in html
    for key in range(1,7):
        assert f'H{key}  /' in html
    for url in re.findall(r'(?:href|src)="([^"]+)"',html):
        if url.startswith('#'):
            assert f'id="{url[1:]}"' in html
        else:
            assert (out/url).is_file() and (out/url).stat().st_size
    assert all(f'href="{p.name}"' in html for p in out.glob('*.csv'))
    assert (out/'release.sha256').read_text().strip()==digest(release/'manifest.json')
    d=pd.read_csv(release/'input.csv').set_index('id')
    maps=pd.read_csv(out/'maps.csv').set_index('id')
    assert maps.index.equals(d.index)
    assert (maps.observed==classify(d[MONTHS].values,d.lat)).all()
    scores=pd.read_csv(out/'scores.csv')
    accuracy=pd.read_csv(out/'accuracy.csv')
    assert len(list(out.glob('raw-*.csv')))==12
    for file in out.glob('raw-*.csv'):
        name=file.stem[4:]
        estimates=pd.read_csv(file,index_col='id')
        assert estimates.index.equals(d.index)
        p=estimates[MONTHS].to_numpy(float,copy=True)
        assert np.isfinite(p).all()
        p[:,12:]=p[:,12:].clip(0)
        mae=np.abs(p-d[MONTHS].values).mean(0)
        s=scores[(scores.run==name)&(scores.region=='global')&(scores.metric=='mae')]
        np.testing.assert_allclose(s.set_index('variable').loc[MONTHS,'value'],mae)
        if name.endswith('-AE'):
            labels=classify(p,d.lat)
            row=accuracy[(accuracy.run==name)&(accuracy.letters==3)].iloc[0]
            assert row.accuracy==pytest.approx((maps.observed==labels).mean())
    groups=pd.read_csv(out/'clusters.csv').set_index('id')
    assert groups.index.equals(d.index)
    a=pd.read_csv(out/'agreement.csv').set_index('partition')
    for k in (5,30):
        key=f'km-{k}-AE'
        assert a.loc[key,'vs_observed']==pytest.approx(adjusted_rand_score(
            groups[key],groups[f'km-{k}-observed']))
    for split in ('fold','continent'):
        c=pd.read_csv(out/f'constraint-{split}.csv')
        assert len(c)==72 and (c[c.model=='ball'].raw_negative==0).all()
        for mode in ('ridge','train','ball'):
            raw=pd.read_csv(out/f'precip-{split}-{mode}.csv',index_col='id')
            assert raw.index.equals(d.index)
            errors=(raw.clip(lower=0)-d[MONTHS[12:]]).abs().mean()
            rows=c[(c.model==mode)&(c.treatment=='clipped')].set_index('month')
            np.testing.assert_allclose(rows.loc[errors.index,'mae_mm'],errors)
    assert len(pd.read_csv(out/'sensitivity.csv'))>0


@pytest.mark.skipif('STUDY1_RELEASE' not in os.environ,reason='Use the pilot command for the real-data test')
def test_real_pilot(tmp_path):
    release=Path(os.environ['STUDY1_RELEASE']).resolve()
    pin=os.environ['STUDY1_PIN']
    verify(release,'release',pin)
    if len(pd.read_csv(release/'input.csv',usecols=['id'],nrows=1001))>1000:
        pytest.fail('Refusing to launch a full job in the pilot test')
    out=Path(os.environ.get('STUDY1_RESULTS',tmp_path/'results')).resolve()
    subprocess.run([sys.executable,str(Path(__file__).with_name('offline.py')),'study1',
                    str(release),'--sha256',pin,'--output',str(out)],check=True)
    check_report(out,release)
