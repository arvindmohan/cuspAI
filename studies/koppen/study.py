"""Run only after review. Input contract in README."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import BallTree
from xgboost import XGBRegressor
from climate import MONTHS, stats, classify
from report import render
from provenance import workspace, atomic, grid_keys

AE=[f'A{i:02}' for i in range(64)]
G=['lat','abs_lat','sin_lon','cos_lon','elevation']


def splits(d,group):
    coords=np.radians(d[['lat','lon']].to_numpy())
    for name in sorted(d[group].unique()):
        test=np.flatnonzero(d[group]==name)
        train=np.flatnonzero(d[group]!=name)
        distance=BallTree(coords[test],metric='haversine').query(coords[train])[0][:,0]
        train=train[distance*6371>=100]
        if not len(train):
            raise ValueError('Empty training fold')
        yield name,train,test


def predict(x,y,folds,method,checkpoint=None):
    out=np.full_like(y,np.nan)
    for number,(_,train,test) in enumerate(folds):
        path=checkpoint.with_name(checkpoint.name+f"-{number}.npy") if checkpoint else None
        if path and path.exists():
            out[test]=np.load(path,allow_pickle=False)
            continue
        if method=='ridge':
            model=make_pipeline(StandardScaler(),Ridge(alpha=10))
            out[test]=model.fit(x[train],y[train]).predict(x[test])
        else:
            workers=max(1,min(4,int(os.environ.get('SLURM_CPUS_PER_TASK','4'))))
            small=len(x)<2000
            def fit_column(j):
                model=XGBRegressor(n_estimators=200,max_depth=6,learning_rate=.06,
                                   random_state=42,tree_method='hist',n_jobs=1 if small else workers)
                model.fit(x[train],y[train,j])
                return model.predict(x[test])
            # Small samples spend more time in threading overhead than training.
            with ThreadPoolExecutor(max_workers=workers if small else 1) as pool:
                out[test]=np.column_stack(list(pool.map(fit_column,range(24))))
        if path:
            with atomic(path) as tmp, tmp.open("wb") as stream:
                np.save(stream,out[test])
    if not np.isfinite(out).all():
        raise ValueError('Missing predictions')
    return out


def scores(d,y,p,group):
    # Sufficient statistics per spatial block for paired resampling.
    actual=np.column_stack([y,*stats(y,d.lat).values()])
    pred=np.column_stack([p,*stats(p,d.lat).values()])
    names=MONTHS+list(stats(y,d.lat))
    for region,idx in [('global',np.arange(len(d))),*d.groupby(group).indices.items()]:
        a=actual[idx]
        e=pred[idx]-a
        blocks,inv=np.unique(d.block.to_numpy()[idx],return_inverse=True)
        sums=np.zeros((len(blocks),6,len(names)))
        np.add.at(sums,inv,np.stack([np.ones_like(a),a,a*a,e,e*e,abs(e)],1))
        rng=np.random.default_rng(42)
        weights=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),200)
        total=np.vstack([np.ones(len(blocks)),weights])@sums.reshape(len(blocks),-1)
        n,t,q,b,r,l=total.reshape(-1,6,len(names)).transpose(1,0,2)
        var=q-t*t/n
        for metric,v in dict(r2=1-r/np.where(var>1e-9,var,np.nan),
                             rmse=np.sqrt(r/n),mae=l/n,bias=b/n).items():
            intervals=np.full((2,len(names)),np.nan)
            defined=np.isfinite(v[1:]).any(axis=0)
            intervals[:,defined]=np.nanpercentile(v[1:,defined],[2.5,97.5],axis=0)
            lo,hi=intervals
            for j,key in enumerate(names):
                yield region,key,metric,v[0,j],lo[j],hi[j]


def cluster_features(x, lat, name, idx):
    """Learn scales on this trial's retained cells, then assign every cell."""
    if name == 'AE':
        return normalize(x)
    z = x.copy().reshape(-1, 2, 12)
    south = np.asarray(lat) < 0
    z[south] = np.roll(z[south], 6, axis=2)
    z = z.reshape(-1, 24)
    return StandardScaler().fit(z[idx]).transform(z)


def cluster(d,spaces,ref,dest):
    (dest/"checkpoints").mkdir(exist_ok=True)
    results=[]
    labels=d[['id','lon','lat']].copy()
    for k in (5,30):
        target=ref if k==30 else np.array([v[0] for v in ref])
        for method in ('km','gmm'):
            for name,x in spaces.items():
                key=f'{method}-{k}-{name}'
                def fit(seed,idx,trial_name="full"):
                    path=dest/"checkpoints"/f"{key}-{seed}-{trial_name}.npy"
                    if path.exists():
                        return np.load(path,allow_pickle=False)
                    model=(KMeans(k,n_init=5,random_state=seed) if method=='km'
                           else GaussianMixture(k,max_iter=500,reg_covar=1e-5,covariance_type='diag',random_state=seed))
                    z=cluster_features(x,d.lat,name,idx)
                    model.fit(z[idx])
                    if method=='gmm' and not model.converged_:
                        return None
                    partition=model.predict(z)
                    with atomic(path) as tmp, tmp.open("wb") as out:
                        np.save(out,partition)
                    return partition
                c=fit(42,slice(None))
                if c is None:
                    results.append([key]+[np.nan]*5)
                    continue
                labels[key]=c
                baseline=labels.get(f'{method}-{k}-observed')
                ari=m.adjusted_rand_score
                seeds,subsets=[],[]
                for seed in (17,31,53):
                    keep=~d.block.isin(pd.Series(d.block.unique()).sample(frac=.2,random_state=seed))
                    for target_list,idx in [(seeds,slice(None)),(subsets,keep)]:
                        trial=fit(seed if target_list is seeds else 42,idx,f"stability-{seed}-{target_list is seeds}")
                        target_list.append(np.nan if trial is None else ari(c,trial))
                results.append([key,ari(target,c),m.normalized_mutual_info_score(target,c),
                                ari(baseline,c) if baseline is not None else np.nan,np.mean(seeds),np.mean(subsets)])
                pd.crosstab(target,c).to_csv(dest/f'overlap-{key}.csv')
    labels.to_csv(dest/'clusters.csv',index=False)
    pd.DataFrame(results,columns=['partition','ARI','NMI','vs_observed','seed_ARI','subset_ARI']).to_csv(dest/'agreement.csv',index=False)


def run(source,dest,release_digest=None):
    d=pd.read_csv(source)
    d['abs_lat']=d.lat.abs()
    d['sin_lon']=np.sin(np.radians(d.lon))
    d['cos_lon']=np.cos(np.radians(d.lon))
    columns=['id','block','continent','coverage',*G,*AE,*MONTHS]
    if d.id.duplicated().any() or d[columns].isna().any().any():
        raise ValueError('Require unique complete rows. See README.')
    y=d[MONTHS].to_numpy(float)
    if (y[:,12:]<0).any():
        raise ValueError('Negative reference precipitation')
    if list(d.id)!=grid_keys(d):
        raise ValueError("Use grid-keyed Study I inputs")
    inputs=[source,source.parent/"coverage.csv",source.parent/"beck_codes.csv"]
    record=source.parent/"README.md"
    if record.exists():
        inputs.append(record)
    workspace(dest,inputs,options={"release":release_digest})
    if release_digest:
        (dest/"release.sha256").write_text(release_digest+"\n")
    if record.exists():
        (dest/"collection.md").write_bytes(record.read_bytes())
    (dest/"checkpoints").mkdir(exist_ok=True)
    d['fold']=np.minimum(4,((d.lon+180)//72).astype(int))
    d.to_csv(dest/'sample.csv',index=False)
    ref=classify(y,d.lat)
    maps=d[['id','lon','lat','coverage','fold']].copy()
    maps['observed']=ref
    spaces={'observed':y,'AE':d[AE].to_numpy()}
    rows,accuracy=[],[]
    for group in ['fold','continent']:
        folds=list(splits(d,group))
        print(f"{group}: fitting precipitation constraints", flush=True)
        from constrained import compare
        try:
            compare(d, spaces["AE"], y, folds, group, dest)
            (dest/(group+"-H6-error.txt")).unlink(missing_ok=True)
        except (ValueError, RuntimeError, ImportError, ArithmeticError) as error:
            (dest/(group+"-H6-error.txt")).write_text(str(error))
        for method in ['ridge','xgb']:
            for features,cols in [('geo',G),('AE',AE),('both',G+AE)]:
                key=f'{group}-{method}-{features}'
                print(key,flush=True)
                p=predict(d[cols].to_numpy(),y,folds,method,dest/"checkpoints"/key)
                frame=pd.DataFrame(p.copy(),columns=MONTHS,index=d.id)
                frame.to_csv(dest/f'raw-{key}.csv')
                p[:,12:]=p[:,12:].clip(0)
                for region,var,metric,value,lo,hi in scores(d,y,p,group):
                    rows.append([key,region,var,metric,value,lo,hi])
                if features!='AE':
                    continue
                predicted=classify(p,d.lat)
                if group=='fold':
                    spaces[method]=p
                    maps[method]=predicted
                    for stat in ['mean','annual']:
                        maps[method+'-'+stat]=stats(p,d.lat)[stat]-stats(y,d.lat)[stat]
                for level in [1,3]:
                    a,b=([v[:level] for v in arr] for arr in [ref,predicted])
                    pd.crosstab(a,b).to_csv(dest/f'confusion-{key}-{level}.csv')
                    accuracy.append([key,level,m.accuracy_score(a,b),m.recall_score(a,b,labels=np.unique(a),average='macro'),
                                     m.f1_score(a,b,average='macro'),(frame[MONTHS[12:]]<0).values.mean()])
    pd.DataFrame(rows,columns='run region variable metric value low high'.split()).to_csv(dest/'scores.csv',index=False)
    pd.DataFrame(accuracy,columns='run letters accuracy balanced macro_F1 clipped_fraction'.split()).to_csv(dest/'accuracy.csv',index=False)
    maps.to_csv(dest/'maps.csv',index=False)
    from validation import validate
    validate(source,dest,d,maps,spaces,splits,predict,scores)
    cluster(d,spaces,ref,dest)
    render(dest)
    if list(dest.glob("*-H6-error.txt")):
        raise RuntimeError("Study I incomplete. Inspect the H6 error file and report.")


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    run(**vars(parser.parse_args()))
