"""Internet-enabled HPC transfer node only. No Google SDK."""
from pathlib import Path
import calendar
import shutil
from urllib.parse import urlsplit
from zipfile import ZipFile
import numpy as np
import pandas as pd
import rasterio
from provenance import atomic,digest
from packages import log

WC='https://geodata.ucdavis.edu/climate/worldclim/2_1/base/'
URLS={f'{key}.zip':WC+f'wc2.1_5m_{key}.zip' for key in ['tavg','prec','elev']}
URLS['beck.zip']='https://api.figshare.com/v2/file/download/61012822'
URLS['land.zip']='https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip'
CDS='reanalysis-era5-land-monthly-means'


def obtain(root,path,source,expected=None):
    import requests
    if not path.exists():
        with atomic(path) as tmp:
            if source.startswith('https://'):
                url=urlsplit(source)
                if url.username or url.password or url.query or url.fragment:
                    raise ValueError('Only public permanent URLs without credentials are accepted')
                with requests.get(source,stream=True,timeout=(30,300)) as response,tmp.open('wb') as stream:
                    response.raise_for_status()
                    for block in response.iter_content(1024*1024):
                        stream.write(block)
            else:
                shutil.copyfile(source,tmp)
            if not tmp.stat().st_size or (expected and digest(tmp)!=expected):
                raise ValueError(f'Invalid download {path.name}')
            if path.suffix=='.zip':
                with ZipFile(tmp) as archive:
                    if archive.testzip():
                        raise ValueError(path.name)
    if expected and digest(path)!=expected:
        raise ValueError(f'Checksum changed for {path.name}')
    log(root,'source',source=source if source.startswith('https://') else Path(source).name,
        file=path.name,bytes=path.stat().st_size,sha256=digest(path))


def era(raw,root):
    import cdsapi
    import xarray as xr
    folder=raw/'era'
    folder.mkdir(exist_ok=True)
    client=None
    for year in range(1971,2021):
        for key,var,short in [('t','2m_temperature','t2m'),('p','total_precipitation','tp')]:
            file=folder/f'{key}_{year}.nc'
            query=dict(product_type=['monthly_averaged_reanalysis'],variable=[var],year=[str(year)],
                       month=[f'{m:02}' for m in range(1,13)],time=['00:00'],
                       data_format='netcdf',download_format='unarchived')
            if not file.exists():
                if client is None:
                    client=cdsapi.Client()
                with atomic(file) as tmp:
                    client.retrieve(CDS,query,str(tmp))
            log(root,'cds',collection=CDS,query=query,file=file.name,sha256=digest(file),bytes=file.stat().st_size)
            with xr.open_dataset(file) as ds:
                time='valid_time' if 'valid_time' in ds.coords else 'time'
                data=ds[short].squeeze(drop=True).transpose(time,'latitude','longitude')
                if key=='t' and data.attrs.get('units')!='K':
                    raise ValueError('Check temperature units')
                if key=='p' and data.attrs.get('units') not in ('m','m/day','m day**-1','m of water equivalent'):
                    raise ValueError('Check daily precipitation units')
                data=data.assign_coords(longitude=((data.longitude+180)%360)-180).sortby('longitude').sortby('latitude',ascending=False)
                if not (np.allclose(np.diff(data.latitude),-.1,atol=2e-5) and
                        np.allclose(np.diff(data.longitude),.1,atol=2e-5) and data.shape==(12,1801,3600)):
                    raise ValueError('Unexpected global grid')
                for month in range(1,13):
                    output=folder/f'{key}_{year}_{month:02}.tif'
                    if output.exists():
                        continue
                    selected=data.where((data[time].dt.year==year)&(data[time].dt.month==month),drop=True)
                    if selected.sizes[time]!=1:
                        raise ValueError('Incomplete monthly time axis')
                    values=selected.values[0].astype('float32')
                    if key=='p':
                        values*=calendar.monthrange(year,month)[1]
                    values[~np.isfinite(values)]=-9999
                    transform=rasterio.transform.from_origin(float(data.longitude[0])-.05,float(data.latitude[0])+.05,.1,.1)
                    with atomic(output) as tmp,rasterio.open(tmp,'w',driver='GTiff',width=3600,height=1801,
                            crs='EPSG:4326',transform=transform,count=1,dtype='float32',nodata=-9999,compress='deflate') as out:
                        out.write(values,1)


def fetch(root,cfg):
    import geopandas as gp
    raw=root/'raw'
    raw.mkdir(exist_ok=True)
    for name,url in URLS.items():
        obtain(root,raw/name,url,cfg.get('pins',{}).get(name))
    if not (raw/'continents.gpkg').exists():
        land=gp.read_file(f"zip://{(raw/'land.zip').resolve()}")
        land=land[['CONTINENT','geometry']].rename(columns={'CONTINENT':'continent'})
        land.geometry=land.geometry.make_valid()
        land.to_file(raw/'continents.gpkg',driver='GPKG')
    era(raw,root)
    return raw
