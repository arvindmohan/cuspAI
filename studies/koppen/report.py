from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import geopandas as gp
import pandas as pd
import numpy as np

def render(folder, synthetic=False):
    read=lambda name: pd.read_csv(folder/(name+'.csv'))
    demo='SYNTHETIC DEMO · Generated values only. No evidence about AlphaEarth.' if synthetic else '2022 AlphaEarth · 1970–2000 WorldClim'
    html=[f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Climate in AlphaEarth</title><style>
    body{{max-width:880px;margin:auto;padding:24px;color:#183345;font:18px/1.55 system-ui}}
    h1,h2{{line-height:1.15}}h2{{margin-top:3em;border-top:2px solid #07867c;padding-top:1em}}
    img{{width:100%}}a,summary{{color:#00665f}}aside{{background:#fff1dc;padding:12px}}
    nav{{columns:2;overflow-wrap:anywhere;font-size:14px}}summary{{cursor:pointer}}</style>
    <aside>{demo}</aside><h1>Can satellite embeddings recover climate?</h1>
    <p>We hide one longitude sector at a time, train outside it and predict its climate from 64 AlphaEarth (AE) numbers per site. We repeat across five sectors. This tests whether a relationship learned elsewhere transfers to a new place.</p>''']
    if synthetic:
        html.append('<p>For this software check we created the embeddings directly from the climate values. A linear model can reverse that calculation. The map shows only generated coordinates on land. Other figures use the full synthetic sample. Neither the scores nor the patterns represent Earth.</p>')
    def finish(name,title,guide,result,data):
        plt.tight_layout()
        plt.savefig(folder/(name+'.png'),dpi=160)
        plt.close()
        html.append(f'<h2>{title}</h2><p>{guide}</p><a href="{name}.png"><img alt="{title}" src="{name}.png"></a><p>{result}</p><a href="{data}.csv">Inspect the numbers</a>')
    teal,orange='#00796f','#bd492b'
    s=read('scores')
    s=s[(s.region=='global')&(s.metric=='r2')&s.run.str.startswith('fold-')]
    labels=['Temperature','Precipitation']
    models=['ridge','xgb']
    titles=['Linear','Nonlinear']
    fig,ax=plt.subplots(figsize=(9,4))
    results=[]
    for j,method in enumerate(models):
        for i,feature in enumerate(['geo','AE','both']):
            group=s[s.run==f'fold-{method}-{feature}'].set_index('variable')
            values=[group.loc[[f'{v}{k:02}' for k in range(1,13)],'value'].mean() for v in 'tp']
            ax.bar(np.arange(2)+j*2+(i-1)*.24,values,.23,color=['#8698a9',teal,orange][i],
                   label=['Location + elevation','AE alone','Both'][i] if j==0 else None)
            if i==0:
                base=np.array(values)
            if i==2:
                t,p=values-base
                results.append(f'{titles[j]} model change in average R² after adding AE to geography: temperature {t:+.3f}, precipitation {p:+.3f}.')
    ax.set_xticks(range(4),[f'{v}\n{m}' for m in titles for v in labels])
    ax.set_ylabel('Average monthly R²')
    ax.axhline(0,color='black',lw=.6)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False)
    finish('skill','1 · Does AE add information beyond location?',
           'We predict 12 monthly temperatures and 12 monthly rainfall or snowfall totals. Each bar averages 12 monthly scores. A score of 1 means perfect predictions, 0 matches guessing the monthly average across test sites, and negative values mean worse guesses. Linear models use weighted sums. Nonlinear models can learn interactions.',
           'Compare orange with gray within each group. A taller orange bar suggests AE helps after accounting for latitude, longitude and elevation. Counting monthly wins alone hides how small a gain can be. '+ ' '.join(results)+' The CSV includes 95% intervals from resampling geographic blocks. They describe uncertainty in each score, not the difference between models.','scores')
    d=read('maps')
    fig,ax=plt.subplots(figsize=(9,3))
    for j,key in enumerate(['observed','ridge','xgb']):
        if j==0: continue
        vals=[(d[key].str[0]==d.observed.str[0]).mean(),(d[key]==d.observed).mean()]
        bars=ax.barh(np.arange(2)+(j-1.5)*.36,vals,.32,color=[teal,orange][j-1],label=titles[j-1])
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=4)
    ax.set_yticks([0,1],['Broad group','Exact class'])
    ax.set_xlim(0,1.16)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
    finish('match','2 · Would we give a place the same climate label?',
           'We apply identical Köppen rules twice, first to the reference climate and then to the predicted monthly values. For example, a non-arid place with a warm summer could switch from temperate to continental if its coldest month shifts from +0.2°C to −0.2°C.',
           'Each bar gives the share of sites with matching labels. Broad groups include tropical and dry climates. Exact classes also distinguish features such as dry summers. A large drop indicates that finer distinctions are harder to recover. Even a small temperature error can change a label near a cutoff.','accuracy')
    world=gp.read_file(Path(__file__).with_name('world.geojson'))
    if synthetic:
        points=gp.points_from_xy(d.lon,d.lat)
        d=d.loc[points.within(world.geometry.union_all())].copy()
    fig,ax=plt.subplots(figsize=(10,5))
    ax.set_facecolor('#e6f2fa')
    world.plot(ax=ax,color='#faf7ef',edgecolor='#a5a8a5',linewidth=.4)
    errors=(d.ridge!=d.observed).astype(int)+(d.xgb!=d.observed).astype(int)
    for i,(label,color) in enumerate(zip(['Both correct','One incorrect','Both incorrect'],[teal,'#e1a020','#ae224d'])):
        part=d[errors==i]
        ax.scatter(part.lon,part.lat,s=12 if len(d)<2000 else 1,c=color,label=label,linewidths=0)
    ax.set(xlim=(-180,180),ylim=(-90,90),xticks=[],yticks=[])
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,markerscale=1 if len(d)<2000 else 5)
    finish('where','3 · Where do both models struggle?',
           'Each dot compares both models with the exact reference class. Red means both missed it. Yellow means only one missed. Blank areas have no retained sample.',
           f'Among {len(d):,} mapped sites, both models missed {(errors==2).mean():.1%} of sites. On real data, concentrations of red would identify places to check for near-threshold errors or sparse observations. The map alone cannot distinguish these explanations. Basemap by Natural Earth.','maps')
    a=read('agreement').set_index('partition')
    fig,ax=plt.subplots(figsize=(9,3.6))
    for j,k in enumerate([5,30]):
        vals=[a.loc[f'km-{k}-{key}','ARI'] for key in ['observed','AE','ridge','xgb']]
        ax.barh(np.arange(4)+(j-.5)*.36,vals,.33,label=f'{k} groups',color=[teal,orange][j])
    ax.set_yticks(range(4),['Reference climate','Raw AE','Linear estimates','Nonlinear estimates'])
    ax.set_xlim(min(-.05,ax.get_xlim()[0]),1)
    ax.set_xlabel('Agreement after accounting for chance')
    ax.legend(frameon=False)
    finish('grouping','4 · Do similar places group together without Köppen labels?',
           'Imagine sorting places into piles by their measurements alone. We ask K-means to form five or thirty piles, then check whether pairs of places fall together as often as Köppen would suggest. The adjusted Rand index is 1 for identical groupings and near 0 for chance agreement. It is not a percentage.',
           'Start with reference climate. Even those measurements may group differently because K-means uses distance and Köppen uses thresholds. Compare raw AE with the two estimates. If only the estimates agree, climate may be recoverable with training even when other features dominate raw similarity.','agreement')
    for error in folder.glob("*-H6-error.txt"):
        html.append(f"<aside>H6 incomplete. Inspect {error.name} before interpreting constraints.</aside>")
    constraint=folder/"constraint-fold.csv"
    if constraint.exists():
        values=read("constraint-fold")
        table=values.groupby(["model","treatment"])[["raw_negative","mae_mm","rmse_mm"]].mean()
        html.append("<details><summary>Does enforcing nonnegative precipitation help?</summary><p>Compare raw and clipped errors in mm, averaged over months. Train constrains only training locations. Ball constrains the full unit ball. Raw negative is the fraction below zero before clipping, ignoring solver noise.</p>"+table.round(4).to_html()+"</details>")
    html.append('<hr><details><summary>All data tables and diagnostics</summary><nav>')
    for path in sorted(folder.glob('*.csv')):
        html.append(f'<a href="{path.name}">{path.name}</a><br>')
    (folder/'index.html').write_text('\n'.join(html)+'</nav></details>',encoding='utf8')
