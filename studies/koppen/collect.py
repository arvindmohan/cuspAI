"""Cluster collection, request generation, response import and publication."""
import argparse
from pathlib import Path
import json
import shutil
import re
import numpy as np
import pandas as pd
from packages import CONFIG,log,publish,save,seal,verify
from provenance import digest,grid_keys
from climate import MONTHS
from ae_cache import BANDS


def plan(config,root):
    cfg=json.loads(config.read_text())
    if not re.fullmatch(r'v[0-9]+\.[0-9]+\.[0-9]+',cfg['version']):
        raise ValueError('Choose a version like v1.0.0')
    if type(cfg['cells'])!=int or cfg['cells']<1:
        raise ValueError('Invalid sample size')
    design=None
    if cfg.get('design'):
        from transfer import read_design
        design=json.loads((config.parent/cfg['design']).read_text())
        read_design(design)
    tasks=design['tasks'] if design else {}
    if set(tasks)!=set(cfg['observations']):
        raise ValueError('Each enabled task needs exactly one reviewed observation source')
    for key,source in cfg['observations'].items():
        if not all(source.get(k) for k in ('source','license','sha256','citation','assumptions')):
            raise ValueError('Document observation provenance for '+key)
        if source['source'].startswith('https://'):
            from urllib.parse import urlsplit
            u=urlsplit(source['source'])
            if u.query or u.username or u.password or u.fragment:
                raise ValueError('Keep credentials outside configuration')
    root.mkdir(parents=True,exist_ok=True)
    spec=dict(collection=cfg,design=design)
    binding=root/'plan.json'
    if binding.exists() and json.loads(binding.read_text())!=spec:
        raise ValueError('Use a new working directory for a different plan')
    save(binding,spec)
    return cfg,design


def panel_inputs(root,cfg,design,base):
    from sources import obtain
    registry=[]
    for task,spec in cfg['observations'].items():
        source=spec['source']
        if not source.startswith('https://'):
            source=str((base/source).resolve())
        path=root/f'{task}.csv'
        obtain(root,path,source,spec['sha256'])
        fields=['station','lon','lat']
        df=pd.read_csv(path,usecols=fields,dtype={'station':str}).drop_duplicates()
        if df.isna().any().any() or not df.lon.between(-180,180).all() or not df.lat.between(-90,90).all():
            raise ValueError('Invalid observation coordinates')
        df.station=task+'/'+df.station
        registry.append(df)
    sites=pd.concat(registry,ignore_index=True) if registry else pd.DataFrame(columns=['station','lon','lat'])
    if sites.station.duplicated().any():
        raise ValueError('Station coordinates changed. Resolve spatial support first.')
    sites.to_csv(root/'station_locations.csv',index=False)
    return sites


def prepare(config,root):
    from prepare import prepare as sample
    from references import stage
    from sources import fetch
    cfg,design=plan(config,root)
    request=root/'request'
    if request.exists():
        verify(request,'request')
        verify(root/'registry','registry')
        return
    log(root,'prepare',version=cfg['version'])
    sites=panel_inputs(root,cfg,design,config.parent)
    if cfg.get('prepared'):
        staged=(config.parent/cfg['prepared']).resolve()
        if not cfg.get('prepared_provenance'):
            raise ValueError('Describe origin, period and processing for prepared inputs')
        log(root,'prepared',description=cfg['prepared_provenance'])
    else:
        staged=root/'reference'
        stage(fetch(root,cfg),staged)
    reg=root/'registry'
    if not reg.exists():
        d,stations=sample(staged,cfg['cells'],sites)
        temp=root/'registry.partial'
        temp.mkdir(exist_ok=True)
        d.to_parquet(temp/'reference.parquet',index=False)
        stations.to_csv(temp/'stations.csv',index=False)
        shutil.copyfile(staged/'beck_codes.csv',temp/'beck_codes.csv')
        shutil.copyfile(root/'station_locations.csv',temp/'station_locations.csv')
        save(temp/'reference_sources.json',{p.name:dict(bytes=p.stat().st_size,sha256=digest(p))
             for p in staged.iterdir() if p.suffix in ('.tif','.gpkg','.csv')})
        seal(temp,'registry',plan=digest(root/'plan.json'))
        publish(temp,reg)
    verify(reg,'registry')
    d=pd.read_parquet(reg/'reference.parquet')
    temp=root/'request.partial'
    temp.mkdir(exist_ok=True)
    d[['id','x','y','lon','lat']].to_parquet(temp/'locations.parquet',index=False)
    (temp/'README.md').write_text('Run collect_gee.py against this directory. Each footprint spans [x,x+1] and [y,y+1] in 10000 m units of EPSG:6933. See manifest for exact settings. No station labels included.\n')
    seal(temp,'request',config=CONFIG,registry=digest(reg/'manifest.json'),count=len(d))
    publish(temp,request)
    log(root,'request',cells=len(d),request=digest(request/'manifest.json'))


def merge_response(d,cells):
    if set(cells.columns)!={'id',*BANDS} or set(d.id)!=set(cells.id):
        raise ValueError('Wrong bands or geographic keys')
    if cells.id.duplicated().any() or d.id.duplicated().any():
        raise ValueError("Duplicate cell in registry or response")
    if not cells.coverage.between(0,1).all():
        raise ValueError('Invalid coverage')
    valid=cells.coverage>0
    if not np.isfinite(cells.loc[valid,BANDS].to_numpy()).all():
        raise ValueError('Incomplete embedding')
    merged=d.merge(cells,validate='one_to_one',on='id')
    merged['included']=(merged.coverage>0)&np.isfinite(merged[MONTHS+['elevation']]).all(axis=1)
    merged['fold']=np.minimum(4,((merged.lon+180)//72).astype(int))
    return merged


def describe_references(cfg):
    if cfg.get('prepared'):
        return "Prepared rasters as documented by the supplier. " + json.dumps(
            cfg["prepared_provenance"], ensure_ascii=False, indent=2)
    return """WorldClim 2.1, five arc-minutes, 1970–2000 monthly temperatures (°C),
monthly precipitation totals (mm) and elevation (m).
CDS ERA5-Land normals for 1971–2000 and 1991–2020 require 30 valid years
per calendar month. Convert K to °C and daily accumulations to mm per month.
Beck 1991–2020 1 km class sampled by mode. Raster means otherwise.
Natural Earth 1:110 million country outlines can omit small islands."""


def assemble(root,response):
    from targets import build
    reg=root/'registry'
    request=root/'request'
    reginfo=verify(reg,'registry')
    req=verify(request,'request')
    ans=verify(response,'response')
    if (reginfo['plan']!=digest(root/'plan.json') or req['registry']!=digest(reg/'manifest.json')
        or ans['request']!=digest(request/'manifest.json')):
        raise ValueError('Plan, registry, request or response mismatch')
    spec=json.loads((root/'plan.json').read_text())
    d=pd.read_parquet(reg/'reference.parquet')
    requested=pd.read_parquet(request/'locations.parquet')
    if list(d.id)!=grid_keys(d) or list(d.id)!=list(requested.id) or list(d.id)!=grid_keys(requested):
        raise ValueError('Changed footprints')
    full=merge_response(d,pd.read_parquet(response/'embeddings.parquet'))
    draft=root/'draft'
    tmp=root/'draft.partial'
    if draft.exists():
        raise FileExistsError(draft)
    tmp.mkdir(exist_ok=True)
    audit=tmp/'audit'
    audit.mkdir(exist_ok=True)
    representative=full[full.representative]
    representative.to_csv(tmp/'coverage.csv',index=False)
    representative[representative.included].to_csv(tmp/'input.csv',index=False)
    retained=full[full.included]
    retained.to_csv(tmp/'transfer.csv',index=False)
    excluded=full.loc[~full.included,['id','coverage','representative','observation',*MONTHS,'elevation']].copy()
    excluded['no_embedding']=excluded.coverage.eq(0)
    excluded['missing_climate']=~np.isfinite(excluded[MONTHS]).all(axis=1)
    excluded['missing_elevation']=~np.isfinite(excluded.elevation)
    excluded.to_csv(audit/'excluded.csv',index=False)
    log(root,'exclusions',rows=len(excluded),no_embedding=int(excluded.no_embedding.sum()),
        missing_climate=int(excluded.missing_climate.sum()),missing_elevation=int(excluded.missing_elevation.sum()))
    shutil.copyfile(reg/'beck_codes.csv',tmp/'beck_codes.csv')
    for path in ['stations.csv','station_locations.csv','reference_sources.json']:
        shutil.copyfile(reg/path,audit/path)
    stations=pd.read_csv(reg/'stations.csv',dtype={'station':str})
    if spec['design']:
        save(tmp/'design.json',spec['design'])
        (tmp/'panels').mkdir(exist_ok=True)
        for task,settings in spec['design']['tasks'].items():
            source=root/f'{task}.csv'
            if digest(source)!=spec['collection']['observations'][task]['sha256']:
                raise ValueError(f'{task} input changed')
            records=pd.read_csv(source,dtype={'station':str})
            if 'id' in records:
                raise ValueError('Station files must not include preassigned sample IDs')
            records.station=task+'/'+records.station
            data=records.drop(columns=['lon','lat']).merge(stations[['station','id','lon','lat']],
                on='station',how='left',validate='many_to_one')
            if data.id.isna().any() or data.groupby('id').station.nunique().max()>1:
                raise ValueError(f'{task}: resolve station-to-grid collisions explicitly')
            data=data[data.id.isin(retained.id)]
            panel=build(data,task,settings['days'])
            if panel.empty:
                raise ValueError('No usable outcomes for '+task)
            panel.to_csv(tmp/'panels'/f'{task}.csv',index=False)
            log(root,'panel',task=task,source_rows=len(records),site_rows=len(data),outcomes=len(panel))
    for name,directory in [('request',request),('response',response),('registry',reg)]:
        shutil.copyfile(directory/'manifest.json',audit/f'{name}.json')
    shutil.copyfile(response/'events.jsonl',audit/'extraction.jsonl')
    shutil.copyfile(root/'plan.json',audit/'plan.json')
    log(root,'assembly',requested=len(full),retained=len(retained))
    shutil.copyfile(root/'events.jsonl',audit/'collection.jsonl')
    (tmp/'README.md').write_text(f"""# {spec['collection']['version']} collection record

Requested {len(full):,} unique land-center cells. Retained {len(retained):,}.
Study I retains {representative.included.sum():,} of {len(representative):,} random cells.
Seed 42, EPSG:6933, 10 km. A center on land can include coast or water.
The finite grid misses polar caps. Missing references further limit coverage.
2022 AE annual means over valid 10 m samples excluding ESA WorldCover v200 class 80.
Missing embeddings, elevation or primary climate months exclude cells. No interpolation.
{describe_references(spec['collection'])}
Check audit/plan.json for licenses, assumptions, task definitions and versions.
See audit/ for extraction history, reference hashes, environments and excluded sites.
Review station support and redistribution rights before sharing. No credentials required.
""")
    seal(tmp,'draft',version=spec['collection']['version'])
    publish(tmp,draft)


def freeze(root,output):
    from offline import preflight
    draft=root/'draft'
    info=verify(draft,'draft')
    preflight(draft)
    if output.resolve().is_relative_to(root.resolve()/"draft"):
        raise ValueError("Release must be outside the draft")
    if output.exists():
        raise FileExistsError('Choose a new release directory')
    temp=output.with_name(output.name+'.partial')
    shutil.copytree(draft,temp)
    (temp/'manifest.json').rename(temp/'audit'/'draft.json')
    for name,record in info["files"].items():
        if digest(temp/name)!=record["sha256"]:
            raise ValueError(f"Payload changed during copy: {name}")
    seal(temp,'release',version=info['version'],draft=digest(draft/'manifest.json'))
    verify(temp,'release')
    publish(temp,output)
    for path in output.rglob('*'):
        if path.is_file():
            path.chmod(0o444)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(required=True)
    for fn,fields in [(prepare,['config','root']),(assemble,['root','response']),(freeze,['root','output'])]:
        sub=commands.add_parser(fn.__name__)
        for key in fields:
            sub.add_argument(key,type=Path)
        sub.set_defaults(action=fn)
    args=vars(parser.parse_args())
    args.pop('action')(**args)
