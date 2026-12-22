"""Offline preflight and analysis dispatcher. No provider SDKs imported."""
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from packages import verify
from provenance import grid_keys,digest
from climate import MONTHS
from study import AE,splits


def preflight(root):
    d=pd.read_csv(root/'input.csv')
    u=pd.read_csv(root/'transfer.csv')
    for frame in (d,u):
        if frame.id.duplicated().any() or list(frame.id)!=grid_keys(frame):
            raise ValueError('Grid identity mismatch')
        if not np.isfinite(frame[MONTHS+AE+['elevation']]).all().all() or (frame[MONTHS[12:]]<0).any().any():
            raise ValueError('Invalid climate or embeddings')
        if not frame.coverage.between(0,1,inclusive='right').all() or set(frame.fold)!=set(range(5)):
            raise ValueError('Coverage or fold problem')
    if not d.representative.all() or set(d.id)!=set(u[u.representative].id):
        raise ValueError('Representative sample changed')
    if len(d)<30 or d.continent.nunique()<2 or d.beck.isna().all():
        raise ValueError('Insufficient geographic support')
    for group in ['fold','continent']:
        list(splits(d,group))
    valid=d[[f'era{year}_{name}' for year in [1971,1991] for name in MONTHS]].dropna()
    if set(d.loc[valid.index,'fold'])!=set(range(5)):
        raise ValueError('Insufficient ERA5-Land shared support')
    if (root/'design.json').exists():
        from transfer import read_design,load_panel
        cfg=json.loads((root/'design.json').read_text())
        available=read_design(cfg)
        for task,spec in cfg['tasks'].items():
            cutoff,end=[pd.to_datetime(spec[k],utc=True) for k in ('cutoff','end')]
            _,_,before,after=load_panel(root/'panels'/f'{task}.csv',u,cutoff,available,end,spec)
            for fold,train,test in splits(u,'fold'):
                count=sum(i in before and len(before[i])>=spec['rows'] for i in train)
                if any(i in after for i in test) and count<min(cfg['budgets']):
                    raise ValueError(f'{task} sector {fold}: insufficient donors for smallest budget')
    print('Preflight passed:',len(d),'representative cells,',len(u),'union cells')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['verify','study1','study2'])
    p.add_argument('dataset',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--sha256')
    args=p.parse_args()
    root=args.dataset.resolve()
    verify(root,'release',args.sha256)
    preflight(root)
    if args.action!='verify':
        if not args.output or args.output.resolve().is_relative_to(root):
            p.error('Choose an output outside the release')
        if args.action=='study1':
            from study import run
            run(root/'input.csv',args.output,release_digest=digest(root/'manifest.json'))
        else:
            if not (root/'design.json').exists():
                p.error('This release has no Study II panels')
            from transfer import run
            run(root/'transfer.csv',root/'panels',root/'design.json',args.output)
        (args.output/'release.sha256').write_text(digest(root/'manifest.json')+'\n')
