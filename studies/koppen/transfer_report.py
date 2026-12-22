"""Paired transfer comparisons. Positive gain always favors the challenger."""
from html import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

LABELS = dict(S1='Random', S2='Nearby', S3='Köppen', S4='Climate cluster',
              S5='Climate distance', S6='AE cluster', S7='AE distance',
              S8='Weighted AE', S9='All sites')


def paired(a, b):
    # Match the same seed and site before averaging repeats. No pooling
    # of dissimilar target units or of multiple budgets.
    on = ['id','block','seed']
    pairs = a[on+['mae']].merge(b[on+['mae']],on=on,validate='one_to_one')
    if pairs.empty:
        return dict(sites=0,blocks=0)
    cells = pairs.groupby(['block','id'])[['mae_x','mae_y']].mean()
    diff = cells.mae_y-cells.mae_x
    blocks = diff.groupby(level=0).agg(['sum','size']).to_numpy()
    ci = [np.nan,np.nan]
    if len(blocks)>1:
        rng = np.random.default_rng(42)
        means = []
        for _ in range(500):
            total,n = blocks[rng.integers(len(blocks),size=len(blocks))].sum(0)
            means.append(total/n)
        ci = np.percentile(means,[2.5,97.5])
    return dict(sites=len(cells),blocks=len(blocks),gain=diff.mean(),low=ci[0],high=ci[1],
                challenger_mae=cells.mae_x.mean(),baseline_mae=cells.mae_y.mean())


def report(dest,summary,contrasts):
    pages = ['''<!doctype html><meta charset="utf-8"><title>Training geography</title>
    <style>body{margin:3rem auto;max-width:940px;font:18px/1.55 system-ui;color:#163747}
    img{width:100%}a{color:#086e66}details{padding:.6em}td,th{padding:6px}</style>
    <h1>Which sites teach us the most about a new region?</h1>
    <p>Each forecast uses earlier observations from other geographic sectors. Only the
    training locations and their weights change. Lower mean absolute error (MAE) is better.
    A positive gain means the first strategy made smaller errors on the same test cases.
    Missing comparisons mean too few eligible sites. The charts compare sites shared by
    each pair, so different bars may cover different places.</p>''']
    for task,tab in summary.groupby('task'):
        pages.append(f'<h2>{escape(task.replace("_"," ").title())}</h2>')
        support=tab[tab.strategy.isin(LABELS)].pivot(index="strategy",columns="budget",values="coverage").rename(index=LABELS)
        pages.append("<p>Share of evaluation sites served at each budget, in percent. Zero means no eligible sites. Column 0 is the entire pool. The weighted strategy always uses all available sites.</p>"+(100*support).round(1).to_html(na_rep="—"))
        if not contrasts.empty and "gain" in contrasts:
            direct=contrasts[(contrasts.task==task) & contrasts.apply(lambda r:(r.strategy,r.baseline) in [("S7","S6"),("S5","S4"),("S7","S5"),("S8","S9")],axis=1)].dropna(subset=["gain"])
            if not direct.empty:
                fig,ax=plt.subplots(figsize=(9,4))
                for (a,b),v in direct.groupby(["strategy","baseline"]):
                    v=v.sort_values("budget")
                    ax.plot(v.budget,v.gain,"o-",label=LABELS[a]+" vs "+LABELS[b])
                ax.axhline(0,color="gray")
                ax.legend(frameon=False)
                ax.set(xlabel="Neighbors or weighting bandwidth rank",ylabel="MAE gain")
                fig.tight_layout()
                fig.savefig(dest/f"{task}-continuous.png",dpi=145)
                plt.close(fig)
                pages.append(f"<h3>Does distance help?</h3><img src={task}-continuous.png alt=Comparison><p>Above zero favors the first strategy on matched sites. Weighted AE uses all observations. See paired.csv for intervals and matched coverage.</p>")
        if not contrasts.empty and 'gain' in contrasts:
            c = contrasts[contrasts.task==task].dropna(subset=['gain'])
            for base,options,note in [
                ('S3',['S4','S5','S6','S7'],'Does another way of choosing sites beat Köppen?'),
                ('S9',['S1','S3','S6','S7'],'Can fewer sites match the entire pool?'),
                ('S1',['exclude-S3','exclude-S4','exclude-S6'],'Does removing the same regime hurt at fixed cost?')]:
                part=c[(c.baseline==base)&c.strategy.isin(options)]
                if part.empty:
                    continue
                fig,ax=plt.subplots(figsize=(9,3.6))
                for key,v in part.groupby('strategy'):
                    v=v.sort_values('budget')
                    label=LABELS.get(key,key.replace('exclude-','Exclude '))
                    line=ax.plot(v.budget,v.gain,'o-',label=label)[0]
                    ax.vlines(v.budget,v.low,v.high,color=line.get_color())
                ax.axhline(0,color='#778899',lw=.8)
                ax.set(xlabel='Training sites',ylabel='MAE gain in target units')
                ax.legend(frameon=False,ncol=2)
                fig.tight_layout()
                path=f'{task}-{base}.png'
                fig.savefig(dest/path,dpi=145)
                plt.close(fig)
                pages.append(f'<h3>{note}</h3><img src="{path}" alt="{note}"><p>Above zero beats {LABELS[base]}. Vertical lines span the middle 95% of spatial block resamples. Check paired.csv for site counts.</p>')
        pages.append('<details><summary>All strategies, including weighting and whole-regime exclusions</summary>'+
                     tab.drop(columns='task').round(4).to_html(index=False)+'</details>')
    pages.append('<p>In distance.csv, positive rank correlation means more distant donors tend to produce larger errors. Error prediction gain compares a distance-based estimate with a constant error estimate. These are diagnostics, not coverage guarantees.</p>')
    for file in sorted(dest.iterdir()):
        if file.suffix in ('.csv','.json'):
            pages.append(f'<a href="{file.name}">{file.name}</a> · ')
    (dest/'index.html').write_text('\n'.join(pages),encoding='utf8')


def reliability(f,inner):
    keys=['ae_mean','ae_min','km_mean','climate_mean']
    mean=f.groupby(['fold','id'],as_index=False)[['mae',*keys]].mean()
    for key in keys:
        estimates=[]
        for fold,test in mean.groupby('fold'):
            other=inner[inner.outer==fold].groupby('id')[['mae',key]].mean()
            if other[key].nunique()<2:
                continue
            curve=IsotonicRegression(out_of_bounds='clip').fit(other[key],other.mae)
            actual=test.mae.to_numpy()
            estimates.extend(np.abs(actual-other.mae.mean())-np.abs(actual-curve.predict(test[key])))
        rho=spearmanr(mean[key],mean.mae).statistic if mean[key].nunique()>1 and mean.mae.nunique()>1 else np.nan
        yield dict(distance=key,rho=rho,error_prediction_gain=np.mean(estimates) if estimates else np.nan,
                   sites=len(estimates),available_sites=len(mean))


def summarize(dest):
    import json
    from process_comparison import process_comparison
    cfg=json.loads((dest/'design.json').read_text())
    comparisons,diagnostics,totals,process=[],[],[],[]
    def collect(path):
        yield from pd.read_csv(path,chunksize=100000)
    # Limit the working set to one outcome. Inner folds never enter primary metrics.
    for task,spec in cfg['tasks'].items():
        def read(name):
            return pd.concat([chunk[chunk.task==task] for chunk in collect(dest/name)],ignore_index=True)
        frame=read('errors.csv')
        if frame.empty:
            raise ValueError(f'No eligible evaluation data for {task}')
        inner=read('inner.csv')
        groups={k:v for k,v in frame.groupby(['strategy','budget'])}
        population=groups['S9',0]
        denominator=population.id.nunique()
        process.append(frame.loc[frame.strategy.isin(['S1','S3','S4','S5','S6','S7']),
                                 ['id','block','seed','budget','task','strategy','mae']])
        for (name,b),f in groups.items():
            meta=dict(task=task,strategy=name,budget=b)
            cells=f.groupby('id')[['mae','mse','bias','sites','effective_sites']].mean()
            totals.append(dict(**meta,targets=len(cells),available=denominator,
                               coverage=len(cells)/denominator,seed_coverage=len(f)/len(population),
                               mae=cells.mae.mean(),rmse=np.sqrt(cells.mse.mean()),bias=cells.bias.mean(),
                               training_sites=cells.sites.mean(),effective=cells.effective_sites.mean(),
                               rows=f.training_rows.mean(),fit_predict_seconds=f.seconds.sum()))
            calibration=inner[(inner.strategy==name)&(inner.budget==b)]
            diagnostics.extend({**meta,**v} for v in reliability(f,calibration))
            baselines=[('S9',0)]
            if b:
                baselines.extend((s,b) for s in ('S1','S2','S3','S4','S5','S6','S7'))
            for base,size in baselines:
                if name==base or (base,size) not in groups:
                    continue
                row=paired(f,groups[base,size])
                row['paired_coverage']=row['sites']/denominator
                if base=='S9' and name in LABELS and name!='S8' and b:
                    row['margin']=spec['margin']
                    if np.isfinite(row.get('low',np.nan)):
                        row['noninferior']=row['low'] > -spec['margin']
                comparisons.append(dict(**meta,baseline=base,**row))
        for name in LABELS:
            for b in cfg['budgets']:
                if name!='S9' and (name,b) not in groups:
                    totals.append(dict(task=task,strategy=name,budget=b,targets=0,available=denominator,coverage=0,seed_coverage=0))
    summary=pd.DataFrame(totals)
    contrasts=pd.DataFrame(comparisons)
    summary.to_csv(dest/'performance.csv',index=False)
    summary[['task','strategy','budget','targets','available','coverage','seed_coverage']].to_csv(dest/'support.csv',index=False)
    contrasts.to_csv(dest/'paired.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(dest/'distance.csv',index=False)
    process_comparison(pd.concat(process,ignore_index=True)).to_csv(dest/'process_comparison.csv',index=False)
    report(dest,summary,contrasts)
