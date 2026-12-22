"""Seven questions for the reader. All plots and tables work offline."""
from pathlib import Path
from html import escape
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import geopandas as gp
import pandas as pd
import numpy as np

TEAL, ORANGE, GRAY = '#006961', '#b34823', '#546981'
INK = '#142e42'
MODELS = [('ridge', 'Linear', TEAL), ('xgb', 'Tree model', ORANGE)]
STYLE = """
*{box-sizing:border-box}body{margin:auto;background:#fcfbf6;color:#142e42;
font:18px/1.58 system-ui,sans-serif;max-width:940px;padding:4vw}
h1,h2{line-height:1.15;letter-spacing:-.035em}h1{font-size:clamp(32px,5vw,55px);margin:.45em 0}
h2{font-size:clamp(24px,3vw,32px);margin:.4em 0}
small,nav{font-size:14px;font-weight:650;color:#006961;letter-spacing:.04em}
nav{display:flex;gap:1.1em;flex-wrap:wrap}section{margin-top:2.6em;border-top:1px solid #9ab3b2;padding-top:1.4em}
a{color:#006961;text-underline-offset:3px}img{display:block;width:100%;margin:1.25em 0}
aside{border-left:4px solid #006961;background:#edf4f0;padding:.85em 1.1em}
.links{font-size:15px}summary{cursor:pointer;font-weight:600}
details{margin:1.2em 0}details div{columns:2;overflow-wrap:anywhere;font-size:14px}
@media(max-width:660px){body{font-size:16px}details div{columns:1}}
"""


def chart(width=9, height=3.65):
    fig, ax=plt.subplots(figsize=(width,height), layout='constrained')
    fig.set_facecolor('#fcfbf6')
    ax.set_facecolor('#fcfbf6')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,labelcolor=INK)
    ax.set_axisbelow(True)
    return fig,ax


def legend(ax, columns=2):
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=columns,frameon=False)


def render(folder, synthetic=False):
    def read(name):
        return pd.read_csv(folder/(name+'.csv'))
    def links(files):
        return ' &nbsp;·&nbsp; '.join(f'<a href="{f}">{escape(label)}</a>' for f,label in files)
    def section(key,phase,title,guide,fig,interpretation,files):
        fig.savefig(folder/(key+'.png'),dpi=165)
        plt.close(fig)
        html.append(f"""<section id="{key}"><small>{phase}</small><h2>{title}</h2>
        <p>{guide}</p><a href="{key}.png"><img alt="{title}" src="{key}.png"></a>
        <aside>{interpretation}</aside><p class="links">{links(files)}</p></section>""")

    d=read('maps')
    n=len(d)
    record=folder/'collection.md'
    notes=record.read_text() if record.exists() else ''
    pilot=notes.startswith('# Study I pilot')
    status='PILOT · SIX CONTINENTS' if pilot else 'SPATIAL HOLDOUTS'
    if synthetic:
        status='SYNTHETIC DEMO · GENERATED DATA ONLY'
    scores=read('scores')
    monthly=scores[scores.variable.str.fullmatch('[tp][0-9]{2}')].copy()
    monthly['climate']=monthly.variable.str[0]
    global_rows=monthly[monthly.region=='global']
    means=global_rows.groupby(['run','metric','climate']).value.mean()
    def avg(method,field,features='AE',split='fold',metric='r2'):
        return means[f'{split}-{method}-{features}',metric,field]
    exact=(d.ridge==d.observed)
    broad=d.ridge.str[0]==d.observed.str[0]
    html=[f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Study I · Climate in AlphaEarth</title><style>{STYLE}</style><body>
    <small>STUDY I &nbsp; / &nbsp; {status} &nbsp; / &nbsp; {n:,} CELLS</small>
    <h1>How much climate can we read from AlphaEarth?</h1>
    <p>AlphaEarth (AE) describes each patch of land with 64 numbers. We average them across each 10 km cell, freeze them, and teach a model to recover the typical temperature and precipitation for each month. We hide one of five longitude sectors at a time and remove training cells within 100 km of the test cells.</p>
    <aside><b>Start here.</b> With AE alone, the linear model scores {avg('ridge','t'):.2f} for temperature and {avg('ridge','p'):.2f} for precipitation on average across months (R²). Its estimates reproduce the exact Köppen label at {exact.sum():,} of {n:,} sites. Can we also find similar places directly, without training a model? See <a href="#grouping">H5</a>.</aside>"""]
    if pilot:
        html.append('<p><b>Small pilot.</b> These sites exclude Antarctica. A few sites can change the estimates substantially. Use this run to understand the tests before drawing global conclusions.</p>')
    if pilot or 'WorldClim 2.1' in notes:
        html.append('<p>Our primary reference is WorldClim 2.1 for 1970–2000. We apply the Köppen rules ourselves. The published Beck map is a separate cross-check for 1991–2020.</p>')
    if synthetic:
        html.append('<p>All values are fabricated to test software. The map alone filters simulated points to the land outlines.</p>')
    html.append("""<p>We estimate long-term monthly averages from the 2022 surface. This tests recovery of historical patterns. It cannot establish weather forecasting skill. AE training included ERA5-Land climate information, so agreement can reflect prior supervision.</p>
    <nav><a href="#signal">H1 · Climate</a><a href="#gain">H2 · Geography</a>
    <a href="#transfer">H3 · Continents</a><a href="#match">H4 · Labels</a>
    <a href="#grouping">H5 · Clusters</a><a href="#rain">H6 · Rainfall</a>
    <a href="#data">Data</a></nav>""")
    summary=monthly.groupby(['run','region','metric','climate'],as_index=False).value.mean()
    summary.to_csv(folder/'monthly-means.csv',index=False)
    base=[('monthly-means.csv','Average scores'),('scores.csv','Monthly scores and intervals')]

    fig,ax=chart(height=4.1)
    ax.axhline(0,color=GRAY,lw=.9)
    ax.axvline(12,color='#a9bbbe',lw=1)
    ax.grid(axis='y',alpha=.22)
    for method,label,color in MODELS:
        group=global_rows[(global_rows.run==f'fold-{method}-AE')&(global_rows.metric=='r2')].set_index('variable')
        for j,v in enumerate('tp'):
            vals=group.loc[[f'{v}{m:02}' for m in range(1,13)],'value']
            ax.plot(np.arange(12)+13*j,vals,'-',color=color,
                    marker='o' if method=='ridge' else 's',ms=5,label=label if j==0 else None)
            ax.text(.255+.49*j,.96,['Temperature','Precipitation'][j],ha='center',va='top',
                    transform=ax.transAxes,weight='bold',color=INK)
    ax.set_ylim(top=1.22)
    ax.set_yticks([v for v in ax.get_yticks() if ax.get_ylim()[0] <= v <= 1])
    ax.set_xticks([*range(12),*range(13,25)],list('JFMAMJJASOND')*2)
    ax.set_ylabel('Held-out R²')
    legend(ax)
    section('signal','H1  /  Reading the climate signal','Which is easier to recover, temperature or precipitation?',
        'Read each half from January to December. Each dot compares estimates with reference values across held-out places for that month. R² of 1 is perfect, 0 matches guessing the test-site average, and negative means worse. The linear model adds weighted AE values. XGBoost uses trees that can learn interactions.',
        fig,f'For temperature the linear and tree models average <b>{avg("ridge","t"):.3f} and {avg("xgb","t"):.3f}</b>. For precipitation they average <b>{avg("ridge","p"):.3f} and {avg("xgb","p"):.3f}</b>. Strong linear scores mean simple combinations of AE features recover climate. The ranking can change with sample size. Precipitation below zero is set to zero here. H6 measures what that changes.',
        base+[('raw-fold-ridge-AE.csv','Raw linear estimates'),('raw-fold-xgb-AE.csv','Raw tree estimates')])

    fig,ax=chart()
    ax.axhline(0,color=GRAY,lw=.8)
    ax.grid(axis='y',alpha=.2)
    order=[(m,v) for m,_,_ in MODELS for v in 'tp']
    for offset,feature,color,label in [(-.18,'geo',GRAY,'Geography alone'),(.18,'both',TEAL,'Geography + AE')]:
        bars=ax.bar(np.arange(4)+offset,[avg(m,v,feature) for m,v in order],.34,color=color,label=label)
        ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.margins(y=.2)
    ax.set_xticks(range(4),[f'{field}\n{label}' for _,label,_ in MODELS for field in ['Temperature','Precipitation']])
    ax.set_ylabel('Mean monthly R²')
    legend(ax)
    gain=[avg(m,v,'both')-avg(m,v,'geo') for m,v in order]
    section('gain','H2  /  The geographic baseline','What does AE add once we know the location?',
        'Compare the two bars in each pair. Gray uses latitude, longitude and elevation. Green adds AE to the same model on exactly the same places. A taller green bar means a gain over what geography alone could explain.',
        fig,f'Adding AE changes average temperature and precipitation R² by <b>{gain[0]:+.3f} and {gain[1]:+.3f}</b> for the linear model and <b>{gain[2]:+.3f} and {gain[3]:+.3f}</b> for trees. These are score differences. Small gaps may be sensitive to the sample. The 95% intervals in the CSV resample 500 km blocks for each score separately and cannot establish significance of a gap.',base)

    sample=read('sample')
    counts=sample.continent.value_counts().sort_index()
    fig,ax=chart(height=2.4+.43*len(counts))
    ax.grid(axis='x',alpha=.2)
    for j,(m,label,color) in enumerate(MODELS):
        g=summary[(summary.run==f'continent-{m}-AE')&(summary.metric=='mae')&(summary.climate=='p')].set_index('region')
        ax.scatter(g.loc[counts.index,'value'],np.arange(len(counts))+.19*j,s=60,marker=['o','s'][j],label=label,color=color)
    ax.set_yticks(np.arange(len(counts))+.095,[f'{k}  ({v:,})' for k,v in counts.items()])
    ax.set_xlim(left=0)
    ax.set_xlabel('Mean absolute precipitation error  ·  mm per month')
    legend(ax)
    def mae(v,split):
        return avg('ridge',v,split=split,metric='mae')
    section('transfer','H3  /  A different test of distance','What happens when we hide an entire continent?',
        'For each row we exclude that whole continent and a 100 km buffer from model training. Dots farther left mean smaller errors. The number in parentheses counts test cells. We show precipitation in millimetres so you can picture the size of a miss.',
        fig,f'Across all cells the linear model’s typical absolute precipitation error changes from <b>{mae("p","fold"):.1f} to {mae("p","continent"):.1f} mm</b> when we switch from sectors to continents. Temperature changes from {mae("t","fold"):.2f} to {mae("t","continent"):.2f} °C. The pooled result weights every cell equally. Small regional samples are less reliable, and wet regions have more room for large errors.',base+[('sample.csv','Cell locations and inputs')])

    fig,ax=chart(height=3)
    for j,(m,label,color) in enumerate(MODELS):
        vals=[(d[m].str[0]==d.observed.str[0]).mean(),(d[m]==d.observed).mean()]
        bars=ax.barh(np.arange(2)+(j-.5)*.36,vals,.31,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=4)
    ax.set_yticks([0,1],['Broad group','Exact class'])
    ax.set_xlim(0,1.14)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    legend(ax)
    section('match','H4  /  Applying Köppen rules','Would we give the same place the same climate label?',
        'We apply the same decision tree twice. First we use the reference monthly climate, then the 24 monthly values estimated from AE in the sector holdouts. Broad agreement means the same first letter, such as C for temperate. Exact agreement also requires any seasonal and temperature subtypes.',
        fig,f'The linear model gets <b>{broad.sum():,} broad groups</b> right. Of these, {(broad & ~exact).sum():,} miss the finer label. Even a small error can flip a decision. For a moist location with warm summers, a coldest month shifting from +0.2 °C to −0.2 °C can move it from temperate to continental. This compares two applications of the rules, independent of the published Beck map.',
        [('accuracy.csv','Agreement and class-balanced scores'),('thresholds.csv','Distance to cutoffs'),('beck.csv','Separate Beck comparison')])

    world=gp.read_file(Path(__file__).with_name('world.geojson'))
    if synthetic:
        d=d.loc[gp.points_from_xy(d.lon,d.lat).within(world.geometry.union_all())]
    fig,ax=chart(height=5.1)
    ax.set_facecolor('#e1edf5')
    world.plot(ax=ax,color='#fffaf0',edgecolor='#a9b3b4',linewidth=.45)
    errors=(d.ridge!=d.observed).astype(int)+(d.xgb!=d.observed).astype(int)
    for i,(label,color) in enumerate(zip(['Both correct','One missed','Both missed'],[TEAL,'#d78d00','#b42050'])):
        part=d[errors==i]
        ax.scatter(part.lon,part.lat,s=15 if len(d)<2000 else 1,c=color,label=label,linewidths=0)
    ax.set(xlim=(-180,180),ylim=(-90,90),xticks=[],yticks=[])
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False,markerscale=1 if len(d)<2000 else 5)
    section('where','H4  /  Geographic context','Where do both models miss the exact class?',
        'Each dot represents the center of a sampled cell. Green means both models agree with the reference label, gold means only one agrees and red means neither agrees. Blank areas have no retained sample. Dots can overlap.',
        fig,f'<b>{(errors==2).sum():,} of {len(d):,} mapped cells</b> have two misses. Check the site IDs against the threshold table before attributing a pattern to a physical process. Coastlines are approximate, small islands can be absent and the grid excludes polar caps. Basemap by Natural Earth.',
        [('maps.csv','Labels by site'),('thresholds.csv','Decision margins'),('retention.csv','Sampling exclusions')])

    a=read('agreement').set_index('partition')
    fig,ax=chart(height=3.9)
    for j,k in enumerate([5,30]):
        vals=[a.loc[f'km-{k}-{key}','ARI'] for key in ['observed','AE','ridge','xgb']]
        bars=ax.barh(np.arange(4)+(j-.5)*.38,vals,.33,label=f'{k} groups',color=[TEAL,ORANGE][j])
        ax.bar_label(bars,fmt='%.3f',padding=4)
    ax.set_yticks(range(4),['Reference climate','Raw AE','Linear estimates','Tree estimates'])
    ax.set_xlim(min(-.06,ax.get_xlim()[0]-.06),1.12)
    ax.set_xlabel('Adjusted Rand index against Köppen')
    legend(ax)
    raw=a.loc['km-30-AE']
    reference=a.loc['km-30-observed']
    section('grouping','H5  /  Discovering groups','Does AE put the same places together without seeing labels?',
        'Imagine choosing two sites. Would both systems put them together, or would both separate them? The adjusted Rand index (ARI) summarizes those decisions across all pairs after allowing for chance. Identical groupings score 1, random agreement averages 0 and negative scores are possible. A score of 0.30 does not mean 30% of sites matched.',
        fig,f'K-means sorts sites by similarity. Compare bars of the same color against the same Köppen reference, broad for 5 groups and detailed for 30. With 30 groups, climate scores <b>{reference.ARI:.3f}</b> and raw AE <b>{raw.ARI:.3f}</b> against Köppen. Compare the two partitions <em>directly</em> and their ARI is <b>{raw.vs_observed:.3f}</b>. Similar scores against a third system can hide different memberships. Raw AE’s average agreement with its own reruns after dropping blocks is {raw.subset_ARI:.3f}. The estimated-climate rows use supervised predictions, so only the raw AE row tests the original embedding geometry.',
        [('agreement.csv','Direct comparisons and stability'),('clusters.csv','Membership by cell'),('overlap-km-30-AE.csv','AE groups × Köppen labels')])

    problems=list(folder.glob('*-H6-error.txt'))
    if problems or not (folder/'constraint-fold.csv').exists():
        html.append('<section id="rain"><h2>H6 incomplete</h2>Do not interpret the precipitation constraints. '+
                    links([(p.name,p.name) for p in problems])+'</section>')
    else:
        table=read('constraint-fold').groupby(['model','treatment'])[['mae_mm','raw_negative']].mean()
        models=['ridge','train','ball']
        fig,ax=chart(height=3.35)
        for j,(name,label,color) in enumerate([('raw','As fitted',GRAY),('clipped','After setting negatives to zero',TEAL)]):
            vals=[table.loc[(m,name),'mae_mm'] for m in models]
            bars=ax.barh(np.arange(3)+(j-.5)*.36,vals,.32,label=label,color=color)
            ax.bar_label(bars,fmt='%.2f',padding=4)
        ax.set_yticks(range(3),['Ordinary linear','Constrain training sites','Constrain all valid vectors'])
        ax.set_xlim(0,max(1,table.mae_mm.max()*1.17))
        ax.set_xlabel('Mean absolute precipitation error  ·  mm per month')
        legend(ax)
        neg=[table.loc[(m,'raw'),'raw_negative'] for m in models]
        clipped=table.loc[('ridge','clipped'),'mae_mm']
        difference=table.loc[('ball','raw'),'mae_mm']-clipped
        section('rain','H6  /  Physical constraints','What does it cost to rule out negative rainfall?',
            'A linear estimate can fall below zero. If it gives −8 mm and the reference is 2 mm, the error is 10 mm. Resetting it to zero reduces the error to 2 mm. Compare the green bars with the gray ones. Shorter means smaller errors.',
            fig,f'Across {12*n:,} held-out site-months, <b>{neg[0]:.1%}</b> of ordinary estimates are negative. Constraining only training sites leaves <b>{neg[1]:.1%}</b> negative elsewhere. Constraining every AE vector of length at most one leaves <b>{neg[2]:.1%}</b>. Its error differs from ordinary linear estimates clipped at zero by <b>{difference:+.2f} mm/month</b>. A positive difference means the guarantee costs accuracy. It restricts the model even for combinations of features rarely seen on land.',
            [('constraint-fold.csv','Monthly errors'),('precip-fold-ridge.csv','Ordinary estimates'),('precip-fold-train.csv','Training constraint'),('precip-fold-ball.csv','All-vector constraint'),('constraint-continent.csv','Continental check')])

    html.append('<section id="data"><h2>Inspect the evidence</h2>')
    if notes:
        html.append('<details><summary>Sample, sources and periods</summary><p>'+
                    escape(notes).replace('\n','<br>')+'</p></details>')
    html.append('<p>In the tables, t01 and p01 mean January temperature and precipitation. The suffixes run through 12 for December. Fold means a longitude sector was held out. Ridge is the linear model and xgb is the tree model. Use id to join sites across files.</p>')
    files=sorted(folder.glob('*.csv'))
    html.append(f'<details><summary>All {len(files)} data tables</summary><div>')
    html.extend(f'<a href="{p.name}">{p.name}</a><br>' for p in files)
    html.append('</div></details>'+links([(p,p) for p in ['collection.md','manifest.json','release.sha256'] if (folder/p).exists()]))
    html.append('</section></body></html>')
    (folder/'index.html').write_text('\n'.join(html),encoding='utf8')
