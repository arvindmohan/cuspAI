"""Offline fixtures for review. No network credentials or provider calls needed."""
import numpy as np
import pandas as pd
import pytest
from ae_cache import BANDS,cached_cells
from climate import MONTHS
from collect import merge_response
from packages import CONFIG,seal,verify
from provenance import digest
from storage import estimate


def test_package_is_portable_and_pinned(tmp_path):
    package=tmp_path/'draft'
    package.mkdir()
    (package/'payload').write_text('one')
    seal(package,'release')
    pin=digest(package/'manifest.json')
    package=package.rename(tmp_path/'moved')
    verify(package,'release',pin)
    with pytest.raises(ValueError):
        verify(package,'release','0'*64)
    (package/'payload').write_text('two')
    with pytest.raises(ValueError,match='Corrupt'):
        verify(package,'release',pin)


def test_only_matching_site_keys_and_valid_coverage_are_accepted():
    refs=pd.DataFrame(dict(id=['a','b'],lon=[-120,80],elevation=[10,20]))
    refs[MONTHS]=0.
    cells=pd.DataFrame(np.ones((2,len(BANDS))),columns=BANDS)
    cells['id']=['b','a']
    cells.loc[0,'coverage']=0
    assert merge_response(refs,cells).included.tolist()==[True,False]
    with pytest.raises(ValueError):
        merge_response(refs,cells.assign(id=['a','c']))
    with pytest.raises(ValueError):
        merge_response(refs,cells.assign(coverage=1.5))
    with pytest.raises(ValueError):
        merge_response(refs,cells.assign(A02=np.nan))


def test_cache_only_laptop_response(tmp_path):
    pytest.importorskip('pyarrow')
    from collect_gee import extract
    from pyproj import Transformer
    req=tmp_path/'request'
    req.mkdir()
    lon,lat=Transformer.from_crs(6933,4326,always_xy=True).transform(5000,5000)
    d=pd.DataFrame([dict(id='6933_10km_0_0',x=0,y=0,lon=lon,lat=lat)])
    d.to_parquet(req/'locations.parquet',index=False)
    seal(req,'request',config=CONFIG,count=1)
    cache=tmp_path/'cache.db'
    def fixture(batch):
        return pd.DataFrame([dict.fromkeys(BANDS,0.5)]).assign(id=batch.id.values)
    cached_cells(d,cache,CONFIG,fixture)
    out=tmp_path/'response'
    extract(req,'unused',cache,out)
    assert verify(out,'response')['request']==digest(req/'manifest.json')
    assert not list(out.glob('*.db'))
    assert 'fetch' not in (out/'events.jsonl').read_text()


def test_unknown_storage_is_visible():
    cfg=dict(cells=100000,observations={'et':{}})
    design=dict(tasks={'et':{}},budgets=[100],models=['ridge'],seeds=[1])
    rows=estimate(cfg,design)
    assert any(host=='HPC' and size is None for host,_,size in rows)
    assert all(size>0 for host,_,size in rows if host=='Laptop')
