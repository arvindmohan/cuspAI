"""No credentials, imports of study libraries, or network requests."""
import argparse
import json
from pathlib import Path
import shutil

GIB=1024**3


def estimate(cfg,design=None):
    n=cfg['cells']
    upper=n+cfg.get('extra_sites',0)
    if n<1 or upper<n:
        raise ValueError('Invalid sample sizes')
    grid=3600*1801
    rows=[]
    def add(host,component,size):
        rows.append((host,component,int(size) if size is not None else None))
    add('HPC','WorldClim 5 minute archives',155_000_000)
    add('HPC','Beck archive',131_000_000)
    add('HPC','Land polygons and staging',150_000_000)
    add('HPC','WorldClim rasters, uncompressed',25*4320*2160*4)
    add('HPC','Beck raster, uint8',43200*21600)
    add('HPC','ERA5-Land annual NetCDF archives (float32 equivalent)',grid*1200*4)
    add('HPC','ERA5-Land monthly exports (float32 equivalent)',grid*1200*4)
    add('HPC','ERA5-Land normals',grid*48*4)
    add('HPC','Raster and download scratch allowance',2*GIB)
    for host in ('HPC','Laptop'):
        add(host,'GEE request + inventory',upper*96+1_000_000)
        add(host,'GEE response with logs',upper*360+1_000_000)
    add('Laptop','SQLite cache incl. index allowance',upper*3200)
    add('Laptop','Temporary files',upper*500+20_000_000)
    add('HPC','Registry, working tables',upper*1800)
    add('HPC','Frozen inputs + duplicate during publication',upper*2*9500)
    add('HPC','Study I raw predictions and tables',n*17_000)
    add('HPC','Study I checkpoints + plots',n*6000+100_000_000)
    if design:
        seeds=len(design['seeds'])
        models=len(set(design['models']))
        add('HPC','Study II partition checkpoints',models*25*seeds*upper*850)
        for task in design['tasks']:
            source=cfg['observations'][task]
            add('HPC',task+' raw data',source.get('bytes'))
            count=source.get('rows')
            add('HPC',task+' panels (draft and frozen)',count*2*(160+24*len(design['tasks'][task]['features'])) if count else None)
            sites=source.get('sites')
            # One test and four calibration appearances per site and seed.
            # 8 selection strategies + 3 exclusions per budget, S9 + 3 omissions.
            records=5*seeds*models*(11*len(design['budgets'])+4)
            add('HPC',task+' result shards + merged CSVs',sites*records*2*320 if sites else None)
    return rows


def show(rows,host,disk):
    subtotal=0
    missing=False
    for where,name,value in rows:
        if host!=where:
            continue
        print(f'{name:58}', 'UNKNOWN' if value is None else f'{value/GIB:10.3f} GiB')
        missing |= value is None
        subtotal+=value or 0
    print(host,'known subtotal with 30% headroom',round(1.3*subtotal/GIB,2),'GiB')
    if missing:
        print('INCOMPLETE: provide observation bytes, rows and sites before reserving space.')
    if disk:
        print('Filesystem free (user quota may be smaller)',round(shutil.disk_usage(disk).free/GIB,2),'GiB')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('config',type=Path)
    p.add_argument('--disk',type=Path)
    p.add_argument('--host',choices=['Laptop','HPC'])
    p.add_argument('--inventory',action='store_true')
    args=p.parse_args()
    if args.inventory:
        total=0
        for path in sorted(args.config.rglob('*')):
            if path.is_file():
                size=path.stat().st_size
                total+=size
                print(size,path.relative_to(args.config))
        print('Actual logical bytes',total)
    else:
        cfg=json.loads(args.config.read_text())
        design=json.loads((args.config.parent/cfg['design']).read_text()) if cfg.get('design') else None
        for host in ([args.host] if args.host else ['HPC','Laptop']):
            show(estimate(cfg,design),host,args.disk if args.host else None)
