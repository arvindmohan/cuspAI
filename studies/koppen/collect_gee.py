"""Only entry point requiring Earth Engine. Never export credentials."""
import argparse
from pathlib import Path
import time
import pandas as pd
import pyproj
import numpy as np
from ae_cache import cached_cells,BANDS
from packages import CONFIG,log,seal,verify,publish
from provenance import digest,grid_keys


def coverage_rows(features):
    """Fractions share the full cell denominator, including all-water cells."""
    table=pd.DataFrame([f['properties'] for f in features])
    for key in ['land_fraction','valid_fraction']:
        if key not in table:
            table[key]=np.nan
    land,valid=table.land_fraction.astype(float),table.valid_fraction.astype(float)
    ok=land.between(0,1) & valid.between(0,land)
    table['coverage']=(valid / land.where(land>0)).mask(land==0,0.).where(ok)
    return table


def extract(request,project,cache,output):
    verify(request,'request')
    req_id=digest(request/'manifest.json')
    d=pd.read_parquet(request/'locations.parquet')
    if list(d.id)!=grid_keys(d) or d.id.duplicated().any() or d.empty:
        raise ValueError('Invalid cell list')
    if output.exists():
        raise FileExistsError(output)
    work=output.with_name(output.name+'.partial')
    work.mkdir(parents=True,exist_ok=True)
    binding=work/'request.sha256'
    if binding.exists() and binding.read_text()!=req_id:
        raise ValueError('Conflicting unfinished request')
    binding.write_text(req_id)
    cache=cache.expanduser()
    if cache.resolve().is_relative_to(work.resolve()):
        raise ValueError('Keep private cache separate from the response')
    config=CONFIG
    wkt=pyproj.CRS(6933).to_wkt('WKT1_GDAL')
    log(work,'start',sites=len(d))
    image=None

    def fetch(batch):
        import ee
        log(work,"fetch",ids=batch.id.tolist())
        nonlocal image
        if image is None:
            ee.Initialize(project=project)
            image=ee.ImageCollection(config['collection']).filterDate('2022-01-01','2023-01-01').mosaic()
            mask=ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').neq(80)
            image=image.updateMask(mask)
            # Count masked pixels as zero in both full-cell means. Missing
            # properties remain retryable, unlike a confirmed empty mask.
            valid=image.select(0).mask().unmask(0,False).rename('valid_fraction')
            land=mask.unmask(0,False).rename('land_fraction')
            image=image.addBands(valid).addBands(land)
        features=[ee.Feature(ee.Geometry.Rectangle([r.x*10000,r.y*10000,(r.x+1)*10000,(r.y+1)*10000],
                  wkt,False),{'id':str(r.id)}) for r in batch.itertuples()]
        result=image.reduceRegions(collection=ee.FeatureCollection(features),reducer=ee.Reducer.mean(),
                                   scale=10,crs=wkt,tileScale=4).getInfo()
        rows=coverage_rows(result['features'])
        for row in rows[rows.coverage.eq(0)].itertuples():
            log(work,'empty_cell',id=row.id,land_fraction=row.land_fraction)
        return rows

    def retry(batch):
        import ee
        for attempt in range(5):
            try:
                return fetch(batch)
            except (ee.EEException, OSError) as exc:
                log(work,"failure",attempt=attempt+1,error=type(exc).__name__,ids=batch.id.tolist())
                if attempt==4 or not any(code in str(exc).lower() for code in ("429","500","502","503","504","timeout","temporarily")):
                    raise
                time.sleep(2**attempt)
    cells=cached_cells(d,cache,config,retry)
    if cells.coverage.isna().any():
        cells.loc[cells.coverage.isna(),['id']].to_csv(work/'retry.csv',index=False)
        raise ValueError('Missing coverage. Resolve retry.csv and resume with same request and cache.')
    if (work/'retry.csv').exists():
        (work/'retry.csv').rename(work/'recovered.csv')
    cells=cells[['id',*BANDS]].copy()
    cells[BANDS]=cells[BANDS].astype('float32')
    cells.to_parquet(work/'embeddings.parquet',index=False)
    cells.loc[cells.coverage<=0,['id','coverage']].to_csv(work/'missing.csv',index=False)
    log(work,'complete',sites=len(cells),no_coverage=int((cells.coverage<=0).sum()))
    (work/'README.md').write_text('2022 annual AlphaEarth. Float32 means over valid 10 m samples in 10 km EPSG:6933 cells. ESA WorldCover v200 class 80 excluded. Coverage conditional on mask. Cached rows retain previously computed means.\n')
    seal(work,'response',config=config,request=req_id)
    publish(work,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--project',required=True)
    parser.add_argument('--cache',type=Path,default=Path.home()/'Documents/cuspAI-data/earthengine.sqlite')
    parser.add_argument('--output',type=Path,required=True)
    extract(**vars(parser.parse_args()))
