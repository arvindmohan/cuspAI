"""Offline reference staging from official archives and monthly ERA5-Land exports."""
import argparse
from pathlib import Path
import csv
import re
import shutil
from zipfile import ZipFile
import geopandas as gp
import rasterio
import numpy as np
from provenance import atomic,workspace


def extract(archive, member, path):
    if not path.exists():
        with ZipFile(archive) as src,src.open(member) as stream,atomic(path) as tmp,tmp.open('wb') as dst:
            shutil.copyfileobj(stream,dst)


def normal(files, path, var):
    if path.exists():
        return
    total=count=None
    for file in files:
        with rasterio.open(file) as src:
            grid=(src.crs,src.transform,src.shape)
            if total is None:
                reference=grid
                total=np.zeros(src.shape,float)
                count=np.zeros(src.shape,np.uint8)
                profile=dict(driver='GTiff',width=src.width,height=src.height,
                             crs=src.crs,transform=src.transform,count=1,
                             dtype='float32',nodata=-9999,compress='deflate')
            if grid!=reference or src.count!=1 or not src.crs:
                raise ValueError(f'Incompatible monthly grid {file}')
            values=src.read(1,masked=True).astype(float).filled(np.nan)
            valid=np.isfinite(values)
            total[valid]+=values[valid]
            count[valid]+=1
    values=total/30
    values=values-273.15 if var=='t' else values*1000
    values[count!=30]=-9999
    with atomic(path) as tmp,rasterio.open(tmp,'w',**profile) as dst:
        dst.write(values.astype('float32'),1)


def stage(raw,dest):
    monthly={(v,y,m):raw/'era'/f'{v}_{y}_{m:02}.tif'
             for v in 'tp' for y in range(1971,2021) for m in range(1,13)}
    workspace(dest,[raw/f'{k}.zip' for k in ('tavg','prec','elev','beck')]+
              [raw/'continents.gpkg',*monthly.values()])
    land=gp.read_file(raw/'continents.gpkg')
    if not land.crs or land.continent.isna().any() or not land.is_valid.all():
        raise ValueError('Supply valid, labelled continent polygons')
    shutil.copyfile(raw/'continents.gpkg',dest/'continents.gpkg')
    for v,name in [('t','tavg'),('p','prec')]:
        for m in range(1,13):
            extract(raw/f'{name}.zip',f'wc2.1_5m_{name}_{m:02}.tif',dest/f'{v}{m:02}.tif')
            for start in (1971,1991):
                normal([monthly[v,y,m] for y in range(start,start+30)],
                       dest/f'era{start}_{v}{m:02}.tif',v)
    extract(raw/'elev.zip','wc2.1_5m_elev.tif',dest/'elevation.tif')
    extract(raw/'beck.zip','1991_2020/koppen_geiger_0p00833333.tif',dest/'beck.tif')
    with ZipFile(raw/'beck.zip') as src:
        codes=re.findall(r'^\s*(\d+):\s+(\w+)',src.read('legend.txt').decode(),re.M)
    if len(dict(codes))!=30:
        raise ValueError('Check Beck class legend')
    with (dest/'beck_codes.csv').open('w',newline='') as dst:
        csv.writer(dst).writerows([('code','label'),*codes])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('dest',type=Path)
    stage(**vars(parser.parse_args()))
