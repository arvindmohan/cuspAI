"""Cluster only. Sample the reference population before adding observation sites."""
import geopandas as gp
import numpy as np
import pandas as pd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from climate import MONTHS
from provenance import grid_keys


def locate(d):
    from pyproj import Transformer
    x,y=Transformer.from_crs(4326,6933,always_xy=True).transform(d.lon,d.lat)
    return np.floor(x/10000).astype(int),np.floor(y/10000).astype(int)


def observations(sites,land):
    x,y=locate(sites)
    if not ((x>=-1736)&(x<1736)&(y>=-730)&(y<730)).all():
        raise ValueError('Observation site outside analysis extent')
    centers=gp.GeoDataFrame(dict(x=x,y=y),geometry=gp.points_from_xy(
        (x+.5)*10000,(y+.5)*10000),crs=6933).to_crs(4326)
    centers=centers.sjoin(land[['continent','geometry']],predicate='within',how='left')
    if centers.index.has_duplicates or centers.continent.isna().any():
        raise ValueError('Resolve ambiguous or offshore observation cell centers')
    centers['lon'],centers['lat']=centers.geometry.x,centers.geometry.y
    centers['id']=grid_keys(centers)
    centers['station']=sites.station.to_numpy()
    return centers.drop(columns=['geometry','index_right'])


def prepare(root,n,sites):
    # Cylindrical equal-area global projection. Candidate cells centered on land polygons.
    land=gp.read_file(root/'continents.gpkg').to_crs(4326)
    rng=np.random.default_rng(42)
    x=rng.integers(-1736,1736,5*n)
    y=rng.integers(-730,730,5*n)
    points=gp.GeoDataFrame(dict(x=x,y=y),geometry=gp.points_from_xy((x+.5)*10000,(y+.5)*10000),crs=6933)
    d=points.to_crs(4326).sjoin(land[['continent','geometry']],predicate='within').drop_duplicates(['x','y']).head(n).copy()
    if len(d)!=n:
        raise ValueError('Insufficient land cells')
    ll=d.to_crs(4326)
    d['lon'],d['lat']=ll.geometry.x,ll.geometry.y
    d["id"]=grid_keys(d)
    d=pd.DataFrame(d.drop(columns=["geometry","index_right"]))
    d["representative"]=True
    stations=observations(sites,land) if len(sites) else pd.DataFrame(columns=["station","id","lon","lat"])
    if len(stations):
        extra=stations.drop(columns="station").assign(representative=False)
        d=pd.concat([d,extra],ignore_index=True).drop_duplicates("id")
    d["observation"]=d.id.isin(stations.id)
    d=d.reset_index(drop=True)
    d['block']=(d.x//50).astype(str)+'_'+(d.y//50).astype(str)
    extra=[period+'_'+k for period in ('era1971','era1991') for k in MONTHS]
    for key in MONTHS+['elevation','beck']+extra:
        with rasterio.open(root/(key+'.tif')) as src, WarpedVRT(src,crs='EPSG:6933',
             transform=rasterio.transform.from_origin(-17360000,7300000,10000,10000),
             width=3472,height=1460,dtype='float32',nodata=-9999,resampling=Resampling.mode if key=="beck" else Resampling.average) as vrt:
            d[key]=vrt.read(1,masked=True)[729-d.y.values,d.x.values+1736].filled(np.nan)
    return d,stations
