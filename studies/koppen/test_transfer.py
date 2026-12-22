"""Review fixtures. No network or real observations required."""
import numpy as np
import pandas as pd
import pytest
from constrained import fit
from targets import build
from transfer import choices, load_panel
from transfer_report import paired


def test_physical_probes():
    x=np.array([[0.],[.1],[.2],[.3]])
    y=np.array([0.,0.,0.,100.])
    w,b=fit(x,y,'train',alpha=.01)
    assert (x@w+b).min()>=-1e-6
    w,b=fit(x,y,'ball',alpha=.01)
    assert b>=np.linalg.norm(w)-1e-6


def test_selection_and_exclusion():
    groups={'S3':np.array([1,1,2,2,1])}
    distances={key:np.array([.4,.2,.3,.1]) for key in ['S2','S5','S7']}
    results={(name,b):(ids,w) for name,b,ids,w in
             choices(groups,distances,np.arange(4),4,[2,3],np.random.default_rng(0))}
    assert set(results['S3',2][0])=={0,1}
    assert ('S3',3) not in results
    assert set(results['exclude-S3',2][0])=={2,3}
    assert list(results['S7',2][0])==[3,1]
    assert results['S8',2][1].argmax()==3
    assert len(results['S9',0][0])==4


def test_drydown_requires_complete_weather():
    days=pd.date_range('2024-01-01',periods=4)
    d=pd.DataFrame(dict(id=1,issued=days,known=days,x_temp=10,
                        theta=[.4,.35,.3,.25],rain_mm=[2,0,0,0]))
    assert build(d,'drydown',3).target.iloc[0]==pytest.approx(.05)
    assert build(d.drop(index=1),'drydown',3).empty


def test_future_driver_rejected(tmp_path):
    path=tmp_path/'bad.csv'
    pd.DataFrame([dict(id=1,issued='2024-01-01',known='2024-01-02',
                       valid='2024-01-03',x_temp=0,target=1)]).to_csv(path,index=False)
    with pytest.raises(ValueError,match='available'):
        load_panel(path,pd.DataFrame({'id':[1]}),None,None,None)


def test_pairing_discards_unmatched_sites():
    a=pd.DataFrame(dict(id=[1,2,3],block=[1,2,3],seed=42,mae=[2,3,99]))
    b=a.iloc[:2].copy()
    b.mae+=2
    comparison=paired(a,b)
    assert comparison['sites']==2 and comparison['gain']==2


def test_cross_process_effect_only_on_common_sites():
    from process_comparison import process_comparison
    data=pd.DataFrame({'id':[1,1,2,2,1,1], 'task':['et']*4+['streamflow']*2,
                       'block':1, 'seed':1, 'budget':10,
                       'strategy':['S7','S1']*3, 'mae':[1,2,100,1,12,10]})
    row=process_comparison(data).iloc[0]
    assert row.shared_sites==1
    assert row.first_gain==pytest.approx(.5)
    assert row.second_gain==pytest.approx(-.2)


def test_weighted_moments_match_explicit_ridge():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from donors import DonorFit
    x=np.arange(18.).reshape(6,3)
    y=np.arange(6.)**2
    rows=np.arange(6).reshape(3,2)
    w=np.array([1.,2.,3.])
    engine=DonorFit(x,y,rows,'ridge',.01)
    actual=engine.predict(np.arange(3),w,x,None)
    weights=np.repeat(w/w.mean(),2)
    z=StandardScaler().fit(x,sample_weight=weights).transform(x)
    expected=Ridge(alpha=.01*len(y)).fit(z,y,sample_weight=weights).predict(z)
    np.testing.assert_allclose(actual,expected)


def test_grid_mismatch():
    from provenance import grid_keys
    with pytest.raises(ValueError,match='centers'):
        grid_keys(pd.DataFrame(dict(x=[0],y=[0],lat=[10],lon=[45])))


def test_nested_sectors_never_use_outer():
    from transfer import parts
    d=pd.DataFrame(dict(lat=np.zeros(10),lon=np.arange(-162,180,36),fold=np.repeat(range(5),2)))
    for outer,role,held,train,test in parts(d):
        assert outer not in d.fold.iloc[train].values
        if role=='calibrate':
            assert outer not in d.fold.iloc[test].values
        assert held not in d.fold.iloc[train].values


def test_manifest_rejects_changed_data(tmp_path):
    from provenance import workspace
    source=tmp_path/'source'
    source.write_text('before')
    workspace(tmp_path/'run',[source])
    workspace(tmp_path/'run',[source])
    source.write_text('after')
    with pytest.raises(ValueError):
        workspace(tmp_path/'run',[source])


def test_transfer_pipeline_and_restart(tmp_path):
    from transfer import run
    from study import AE,MONTHS
    from provenance import grid_keys
    from pyproj import Transformer
    import json
    n=50
    rng=np.random.default_rng(14)
    x=np.linspace(-1600,1600,n).astype(int)
    lon,lat=Transformer.from_crs(6933,4326,always_xy=True).transform(
        (x+.5)*10000,np.full(n,5000.))
    d=pd.DataFrame(dict(x=x,y=0,lon=lon,lat=lat,fold=((lon+180)//72).astype(int),block=x//50))
    d['id']=grid_keys(d)
    d[AE]=rng.normal(size=(n,64))
    d[MONTHS]=rng.uniform(10,60,size=(n,24))
    source=tmp_path/'sites.csv'
    d.to_csv(source,index=False)
    panels=[]
    for year in (2021,2024,2026):
        p=d[['id','lon','lat']].copy()
        p['issued']=p['known']=f'{year}-05-01'
        p['valid']=f'{year}-05-02'
        p['x_temp']=rng.normal(size=n)
        p['target']=p.x_temp*2+1
        panels.append(p)
    pd.concat(panels).to_csv(tmp_path/'et.csv',index=False)
    spec=dict(source='fixture',version='1',support='cell',units='mm/day',
              independence='generated',protocol='test',features=['x_temp'],days=1,
              rows=1,event=False,cutoff='2025-01-01',end='2027-01-01',margin=.01)
    cfg=dict(classes=5,models=['ridge'],seeds=[7],budgets=[2,100],ridge_penalty=.01,
             embedding_available='2023-01-01',tasks={'et':spec})
    config=tmp_path/'design.json'
    config.write_text(json.dumps(cfg))
    dest=tmp_path/'out'
    run(source,tmp_path,config,dest)
    report=dest/'ridge'
    assert (report/'index.html').exists()
    coverage=pd.read_csv(report/'support.csv')
    assert (coverage[coverage.budget==100].coverage==0).all()
    rows=(report/'errors.csv').read_bytes()
    run(source,tmp_path,config,dest)
    assert rows==(report/'errors.csv').read_bytes()
