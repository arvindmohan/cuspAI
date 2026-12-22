"""Study II. Geographic transfer with a chronological split and frozen site descriptors."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, normalize
from climate import MONTHS, classify
from study import AE, splits
from transfer_report import summarize
from donors import DonorFit, Neighbors
from provenance import workspace, atomic, grid_keys
from time import perf_counter
import shutil

TASKS = ('drydown', 'et', 'soil_moisture_anomaly', 'gpp_anomaly',
         'snow_disappearance', 'streamflow', 'soil_temperature',
         'drought_recovery', 'active_layer_thickness')
GROUPS = ('S3', 'S4', 'S6')


def geography(d):
    lat, lon = np.radians(d[['lat','lon']].to_numpy()).T
    return np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])


def descriptors(d, train, k, seed):
    # Fit the reference partitions on training geography, without response labels.
    y = d[MONTHS].to_numpy(float)
    climate = y.copy().reshape(-1,2,12)
    south = d.lat.to_numpy() < 0
    climate[south] = np.roll(climate[south], 6, axis=2)
    climate = climate.reshape(-1,24)
    climate = StandardScaler().fit(climate[train]).transform(climate)
    ae = normalize(d[AE].to_numpy(float))
    if np.any(np.linalg.norm(ae, axis=1) == 0):
        raise ValueError('Zero embedding cannot define a cosine distance')
    labels = classify(y, d.lat)
    groups = {'S3': labels if k == 30 else np.array([s[0] for s in labels])}
    for key, x in [('S4',climate), ('S6',ae)]:
        model = KMeans(k, n_init=5, random_state=seed).fit(x[train])
        groups[key] = model.predict(x)
    return {'S2':geography(d), 'S5':climate, 'S7':ae}, groups


def load_panel(path, d, cutoff, available, end, spec=None):
    panel = pd.read_csv(path)
    features = sorted(c for c in panel if c.startswith('x_'))
    if not features or panel.empty:
        raise ValueError(f'Empty panel or no x_ features in {path}')
    for key in ['issued','valid','known']:
        panel[key] = pd.to_datetime(panel[key], utc=True, errors='raise')
    if panel[['issued','valid','known','id']].isna().any().any():
        raise ValueError('Missing site or time')
    if panel.duplicated(['id','issued']).any() or not panel.id.isin(d.id).all():
        raise ValueError('Duplicated site/time or unknown site')
    if (panel.known > panel.issued).any() or (panel.valid <= panel.issued).any():
        raise ValueError('Features must be available at issue and outcomes strictly later')
    if spec is not None:
        if sorted(spec["features"]) != features or not all(c in panel for c in ["lon","lat"]):
            raise ValueError("Require reviewed drivers and site coordinates")
        centers=d.set_index("id").loc[panel.id,["lon","lat"]].to_numpy()
        if not np.allclose(centers,panel[["lon","lat"]].to_numpy(),atol=1e-5,rtol=0):
            raise ValueError("Mismatched geographic identity")
        duration=(panel.valid-panel.issued)/pd.Timedelta(days=1)
        if (duration>spec["days"]).any() or (not spec["event"] and (duration!=spec["days"]).any()):
            raise ValueError("Unexpected forecast horizon")
    if not np.isfinite(panel[features+['target']].to_numpy(float)).all():
        raise ValueError('Nonfinite drivers or outcome')
    panel["site"] = pd.Index(d.id).get_indexer(panel.id)
    panel = panel.sort_values(['site','issued']).reset_index(drop=True)
    before = panel[panel.valid < cutoff]
    after = panel[(panel.issued >= max(available, cutoff)) & (panel.valid < end)]
    if before.empty or after.empty:
        raise ValueError(f'No usable observations on one side of cutoff for {path}')
    return panel, features, before.groupby('site').groups, after.groupby('site').groups




def choices(groups, dist, pool, site, sizes, rng, ranking=None):
    # Indices refer to rows of pool. Shared permutation for paired random controls.
    order = rng.permutation(len(pool))
    ranking = ranking or {s:np.argsort(v,kind='stable') for s,v in dist.items()}
    same = {s:g[pool] == g[site] for s,g in groups.items()}
    for b in sizes:
        if b > len(pool):
            continue
        yield 'S1', b, order[:b], None
        for key, idx in ranking.items():
            yield key, b, idx[:b], None
        for key, mask in same.items():
            for name, use in [(key, mask), ('exclude-'+key, ~mask)]:
                selected = order[use[order]]
                if len(selected) >= b:
                    yield name, b, selected[:b], None
        # Rank-based bandwidth. All sites have positive weight. Effective count
        # can differ from b, so this strategy has a separate cost comparison.
        bandwidth = max(1e-9, dist['S7'][ranking['S7'][b-1]])
        weights = np.exp(-np.minimum(dist['S7']/bandwidth, 60))
        yield 'S8', b, np.arange(len(pool)), weights
    yield 'S9', 0, np.arange(len(pool)), None
    for key,mask in same.items():
        if (~mask).any():
            yield 'omit-'+key, 0, np.flatnonzero(~mask), None


def read_design(cfg):
    if cfg['classes'] not in (5,30) or not cfg['tasks']:
        raise ValueError('Choose 5 or 30 classes and at least one reviewed task')
    for key in ('seeds','budgets'):
        values=cfg[key]
        if not values or len(set(values))!=len(values) or any(type(v)!=int or v<1 for v in values):
            raise ValueError(f'Invalid {key}')
    if cfg['ridge_penalty']<=0 or not cfg['models'] or not set(cfg['models'])<={'ridge','xgb'}:
        raise ValueError('Check model configuration')
    available=pd.to_datetime(cfg['embedding_available'],utc=True)
    if pd.isna(available) or available<pd.Timestamp('2023-01-01',tz='UTC'):
        raise ValueError('Verify embedding release date')
    for name,spec in cfg['tasks'].items():
        required=['source','version','support','units','independence','features','days',
                  'rows','cutoff','end','margin','protocol']
        if name not in TASKS or any(not spec.get(k) for k in required):
            raise ValueError(f'Incomplete measurement or equivalence contract: {name}')
        if spec['event'] != (name in ('snow_disappearance','drought_recovery')):
            raise ValueError('Check event definition')
        if any(type(spec[k])!=int or spec[k]<1 for k in ['days','rows']) or not np.isfinite(spec['margin']) or spec['margin']<=0:
            raise ValueError('Expected positive integer days and rows, positive MAE margin')
        start,end=[pd.to_datetime(spec[k],utc=True) for k in ('cutoff','end')]
        if pd.isna(start) or pd.isna(end) or start<available or end<start+pd.DateOffset(years=1,days=spec['days']):
            raise ValueError(f'{name} needs a full issue year plus follow-up after AE availability')
    return available


def parts(d):
    for outer,train,test in splits(d,'fold'):
        yield outer,'test',outer,train,test
        # Block the outer geography AND its buffer throughout inner calibration.
        inner=d.iloc[train].reset_index(drop=True)
        for held,donors,targets in splits(inner,'fold'):
            yield outer,'calibrate',held,train[donors],train[targets]


def partitions(root,d,train,k,seed):
    path=root/f'partition-{seed}.npz'
    if path.exists():
        with np.load(path) as saved:
            return ({s:saved[s] for s in ('S2','S5','S7')},
                    {s:saved[s] for s in GROUPS})
    spaces,groups=descriptors(d,train,k,seed)
    with atomic(path) as tmp,tmp.open('wb') as stream:
        np.savez(stream,**spaces,**groups)
    return spaces,groups


HEADER='task fold seed id block strategy budget sites effective_sites observations mae mse bias ae_mean ae_min climate_mean km_mean outer role seconds training_rows reused'.split()


def evaluate(d,task,data,cfg,root,model):
    panel,features,before,after=data
    x=panel[features].to_numpy(float)
    y=panel.target.to_numpy(float)
    count=cfg['tasks'][task]['rows']
    cutoff=pd.to_datetime(cfg["tasks"][task]["cutoff"],utc=True)
    calibration_start=cutoff-pd.DateOffset(years=1,days=cfg["tasks"][task]["days"])
    early=panel[panel.valid<calibration_start].groupby("site").groups
    calibration=panel[(panel.issued>=calibration_start) & (panel.valid<cutoff)].groupby("site").groups
    for outer,role,fold,train,test in parts(d):
        context=root/'shards'/f'{outer}-{role}-{fold}'
        context.mkdir(parents=True,exist_ok=True)
        eligible,queries=(early,calibration) if role=="calibrate" else (before,after)
        pool=np.array([i for i in train if i in eligible and len(eligible[i])>=count],dtype=int)
        targets=[i for i in test if i in queries]
        if not targets:
            continue
        if not len(pool):
            if role=='calibrate':
                continue
            raise ValueError(f'{task} fold {fold} has no eligible training sites')
        for seed in cfg['seeds']:
            path=context/f'{task}-{seed}.csv'
            if path.exists():
                continue
            rng=np.random.default_rng([seed,int(fold)])
            rows=np.stack([rng.choice(eligible[i],count,replace=False) for i in pool])
            spaces,groups=partitions(context,d,train,cfg['classes'],seed)
            nearest=Neighbors(spaces,pool)
            engine=DonorFit(x,y,rows,model,cfg['ridge_penalty'])
            with atomic(path) as tmp,tmp.open('w',newline='') as stream:
                writer=csv.writer(stream)
                for site in targets:
                    observed=queries[site].to_numpy()
                    dist,ranks=nearest.query(site,max(cfg['budgets']))
                    identity=[task,fold,seed,d.id.iloc[site],d.block.iloc[site]]
                    local=np.random.default_rng([seed,int(fold),int(site)])
                    for name,b,idx,w in choices(groups,dist,pool,site,cfg['budgets'],local,ranks):
                        if w is None:
                            w=np.ones(len(idx))
                        # All sites in one regime omit the same donors.
                        key=None
                        if name=='S9':
                            key=('all',)
                        elif name.startswith('omit-'):
                            key=(name,groups[name[5:]][site])
                        reused=key in engine.reusable
                        start=perf_counter()
                        pred=engine.predict(idx,w,x[observed],key)
                        seconds=perf_counter()-start
                        error=pred-y[observed]
                        if not np.isfinite(error).all():
                            raise ValueError('Non-finite model output')
                        writer.writerow(identity+[name,b,len(idx),w.sum()**2/(w@w),
                            len(pred),np.abs(error).mean(),np.mean(error**2),error.mean(),
                            np.average(dist['S7'][idx],weights=w),dist['S7'][idx].min(),
                            np.average(dist['S5'][idx],weights=w),np.average(dist['S2'][idx],weights=w),
                            outer,role,seconds,len(idx)*count,int(reused)])


def run(sample,panels,config,dest):
    cfg=json.loads(config.read_text())
    available=read_design(cfg)
    d=pd.read_csv(sample).reset_index(drop=True)
    if list(d.id)!=grid_keys(d) or d.id.duplicated().any() or d.block.isna().any():
        raise ValueError('Require distinct verified grid cells')
    if set(d.fold)!=set(range(5)) or not np.array_equal(d.fold,np.minimum(4,((d.lon+180)//72).astype(int))):
        raise ValueError('Study I sector mismatch')
    inputs=[sample,config]+[panels/f'{k}.csv' for k in cfg['tasks']]
    workspace(dest,inputs)
    for model in cfg['models']:
        root=dest/model
        root.mkdir(exist_ok=True)
        (root/'design.json').write_text(json.dumps(cfg,indent=2))
        for task,spec in cfg['tasks'].items():
            cutoff,end=[pd.to_datetime(spec[k],utc=True) for k in ('cutoff','end')]
            data=load_panel(panels/f'{task}.csv',d,cutoff,available,end,spec)
            evaluate(d,task,data,cfg,root,model)
        for role,filename in [('test','errors.csv'),('calibrate','inner.csv')]:
            with atomic(root/filename) as tmp,tmp.open('w',newline='') as stream:
                csv.writer(stream).writerow(HEADER)
                for path in sorted((root/'shards').glob(f'*-{role}-*/*.csv')):
                    with path.open() as src:
                        shutil.copyfileobj(src,stream)
        summarize(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for field in ('sample','panels','config','dest'):
        parser.add_argument(field,type=Path)
    run(**vars(parser.parse_args()))
