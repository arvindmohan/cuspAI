import numpy as np
import pandas as pd
from climate import MONTHS, stats, classify


def margins(x,lat):
    a=stats(x,lat)
    r=a['annual']
    limit=20*a['mean']+np.select([a['winter']>=.7*r,a['summer']>=.7*r],[0,280],140)
    return pd.DataFrame(dict(arid_mm=r-limit,desert_mm=r-limit/2,
        tropical_C=a['cold']-18,continental_C=a['cold'],polar_C=a['hot']-10,
        ice_C=a['hot'],hot_C=a['hot']-22,severe_C=a['cold']+38,
        fourth_C=np.sort(x[:,:12])[:,-4]-10,arid_hot_C=a['mean']-18,
        rainforest_mm=a['dry']-60,monsoon_mm=a['dry']-100+r/25,
        dry_summer_mm=a['sd']-40,summer_ratio_mm=a['sd']-a['ww']/3,
        winter_ratio_mm=a['wd']-a['sw']/10,summer70_mm=a['summer']-.7*r,
        winter70_mm=a['winter']-.7*r))


def validate(source,dest,d,maps,spaces,splits,predict,scores):
    allrows=pd.read_csv(source.parent/'coverage.csv')
    allrows['included']=allrows.id.isin(d.id)
    ok=allrows[MONTHS].notna().all(axis=1)
    allrows['class']='unknown'
    allrows.loc[ok,'class']=classify(allrows.loc[ok,MONTHS].to_numpy(float),allrows.loc[ok,'lat'])
    allrows[['id','lon','lat','continent','class','coverage','included']].to_csv(dest/'coverage.csv',index=False)
    allrows.groupby(['continent','class']).included.agg(['size','sum','mean']).to_csv(dest/'retention.csv')
    frame=maps[['id','observed','ridge','xgb']].copy()
    for name in ['observed','ridge','xgb']:
        frame=pd.concat([frame,margins(spaces[name],d.lat).add_prefix(name+'_')],axis=1)
    frame.to_csv(dest/'thresholds.csv',index=False)
    lookup=pd.read_csv(source.parent/'beck_codes.csv').set_index('code').label
    beck=d.beck.map(lookup)
    comparison=maps[['id','observed','ridge','xgb']].copy()
    comparison['beck']=beck
    comparison.to_csv(dest/'beck.csv',index=False)
    for key in ['observed','ridge','xgb']:
        pd.crosstab(beck,maps[key]).to_csv(dest/f'beck-{key}.csv')
    periods=['era1971','era1991']
    mask=d[[p+'_'+v for p in periods for v in MONTHS]].notna().all(axis=1)
    sub=d[mask].reset_index(drop=True)
    folds=list(splits(sub,'fold'))
    records=[]
    for period in periods:
        y=sub[[period+'_'+k for k in MONTHS]].to_numpy(float)
        for method in ['ridge','xgb']:
            p=predict(spaces['AE'][mask.to_numpy()],y,folds,method,dest/"checkpoints"/f"{period}-{method}")
            p[:,12:]=p[:,12:].clip(0)
            pd.DataFrame(p,index=sub.id,columns=MONTHS).to_csv(dest/f'{period}-{method}.csv')
            records.extend((period,method,*row) for row in scores(sub,y,p,'fold'))
    pd.DataFrame(records,columns='period method region variable metric value low high'.split()).to_csv(dest/'sensitivity.csv',index=False)
