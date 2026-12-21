"""Prepare equal-area samples from local monthly rasters and Earth Engine."""
import argparse
from pathlib import Path
import ee
import numpy as np
import pandas as pd
import geopandas as gp
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from climate import MONTHS


def prepare(root,project,n):
    # Equal Earth global projection. Candidate cells centered on land polygons.
    land=gp.read_file(root/'continents.gpkg').to_crs(8857)
    rng=np.random.default_rng(42)
    x=rng.integers(-1730,1730,5*n)
    y=rng.integers(-840,840,5*n)
    points=gp.GeoDataFrame(dict(x=x,y=y),geometry=gp.points_from_xy((x+.5)*10000,(y+.5)*10000),crs=8857)
    d=points.sjoin(land[['continent','geometry']],predicate='within').drop_duplicates(['x','y']).head(n).copy()
    if len(d)!=n:
        raise ValueError('Insufficient land cells')
    d['id']=np.arange(n)
    ll=d.to_crs(4326)
    d['lon'],d['lat']=ll.geometry.x,ll.geometry.y
    d['block']=(d.x//50).astype(str)+'_'+(d.y//50).astype(str)
    extra=[period+'_'+k for period in ('era1971','era1991') for k in MONTHS]
    for key in MONTHS+['elevation','beck']+extra:
        with rasterio.open(root/(key+'.tif')) as src, WarpedVRT(src,crs='EPSG:8857',
             transform=rasterio.transform.from_origin(-17300000,8400000,10000,10000),
             width=3460,height=1680,dtype='float32',nodata=-9999,resampling=Resampling.mode if key=="beck" else Resampling.average) as vrt:
            d[key]=vrt.read(1,masked=True)[839-d.y.values,d.x.values+1730].filled(np.nan)
    d=pd.DataFrame(d.drop(columns=['geometry','index_right']))
    d.to_csv(root/'candidates.csv',index=False)
    from ae_cache import cached_cells
    asset=(root/'land_asset.txt').read_text().strip()
    config=dict(collection='GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL',year=2022,
                mask=asset,grid='EPSG:8857',cell_m=10000,scale=10,version=1)
    image=None

    def fetch(batch):
        nonlocal image
        if image is None:
            ee.Initialize(project=project)
            image=ee.ImageCollection(config['collection']).filterDate('2022-01-01','2023-01-01').mosaic()
            mask=ee.Image.constant(0).byte().paint(ee.FeatureCollection(asset),1)
            image=image.updateMask(mask)
            image=image.addBands(image.select(0).mask().unmask(0,False).updateMask(mask).rename('coverage'))
        features=[ee.Feature(ee.Geometry.Rectangle([r.x*10000,r.y*10000,(r.x+1)*10000,(r.y+1)*10000],
                  'EPSG:8857',False),{'id':int(r.id)}) for r in batch.itertuples()]
        result=image.reduceRegions(collection=ee.FeatureCollection(features),reducer=ee.Reducer.mean(),
                                   scale=10,crs='EPSG:8857',tileScale=4).getInfo()
        return pd.DataFrame([f['properties'] for f in result['features']])

    cache=Path.home()/'Documents'/'cuspAI-data'/'earthengine.sqlite'
    cells=cached_cells(d,cache,config,fetch)
    full=d.merge(cells,on='id',validate='one_to_one',how='left')
    full.to_csv(root/'coverage.csv',index=False)
    full.dropna(subset=MONTHS+['elevation']+[f'A{i:02}' for i in range(64)]+['coverage']).to_csv(root/'input.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('project')
    p.add_argument('--n',type=int,default=100000)
    prepare(**vars(p.parse_args()))
