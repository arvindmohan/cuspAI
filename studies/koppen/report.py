import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def render(folder):
    html=['''<!doctype html><meta charset="utf-8"><title>Climate in AlphaEarth</title>
    <style>body{max-width:1100px;margin:5% auto;padding:1rem;color:#18374a;font:17px/1.55 system-ui}
    h2{border-top:2px solid #129889;padding-top:1em}a{color:#00675e}
    img{width:100%}table{border-collapse:collapse;font-size:14px}td,th{padding:.4em;border-bottom:1px solid #ccd}
    nav{columns:2}section{overflow:auto}</style>
    <small>GLOBAL LAND / ALPHAEARTH 2022 / WORLDCLIM 1970–2000</small>
    <h1>How much climate can we recover from satellite embeddings?</h1>
    <p>Each point represents a sampled land cell. Predictions exclude its longitude sector and nearby training points.
    These estimates measure recovery of historical climate normals. They do not measure weather forecast skill.</p>''']
    def figure(name,title,caption,data):
        plt.tight_layout()
        plt.savefig(folder/(name+'.png'),dpi=155)
        plt.close()
        html.append(f'<h3>{title}</h3><p>{caption}</p><a href="{name}.png"><img alt="{title}" src="{name}.png"></a><a href="{data}.csv">Inspect data</a>')
    def table(name):
        html.append('<section>'+pd.read_csv(folder/(name+'.csv')).round(3).to_html(index=False,border=0)+'</section>')
    html.append('<h2>01 · Can we recover the seasonal cycle?</h2>')
    s=pd.read_csv(folder/'scores.csv')
    s=s[(s.region=='global')&(s.metric=='r2')&s.run.str.startswith('fold-')]
    fig,axes=plt.subplots(2,1,figsize=(11,7))
    for ax,v,label in zip(axes,'tp',['Temperature','Precipitation']):
        for key,g in s[s.variable.str.fullmatch(v+'[0-9]{2}')].groupby('run'):
            ax.plot(range(1,13),g.value,'o-',label=key[5:])
        ax.set(xticks=range(1,13),ylabel=label+' R²')
        ax.axhline(0,color='grey',lw=.7)
    axes[0].legend(ncol=3)
    figure('monthly','Monthly prediction skill','Higher is better. Negative R² means the test mean beats the model. Compare AE with geography alone and both together. The table includes regional scores and block bootstrap limits.','scores')
    def draw(df,col,c,**kw):
        plt.figure(figsize=(11,5))
        plt.scatter(df.lon,df.lat,c=c,s=1,**kw)
        plt.title(col)
        plt.axis('off')
    d=pd.read_csv(folder/'maps.csv')
    for col in ['coverage','ridge-mean','xgb-mean','ridge-annual','xgb-annual']:
        if col=='coverage':
            draw(d,col,d[col],cmap='viridis',vmin=0,vmax=1)
            note='Fraction of land pixels with embeddings in retained cells.'
        else:
            lim=max(.001,d[col].abs().quantile(.98))
            draw(d,col,d[col],cmap='RdBu_r',vmin=-lim,vmax=lim)
            note='Red indicates overprediction, blue underprediction. Colors saturate at the 98th percentile of absolute error. Units are '+('°C.' if 'mean' in col else 'mm/year.')
        plt.colorbar(shrink=.6)
        figure(col,col,note,'maps')
    html.append('<h2>02 · Do the reconstructed climates cross the right thresholds?</h2><p>One letter scores broad groups. Three retains the full code. Balanced accuracy gives each observed class equal weight. Clipped fraction counts negative monthly precipitation estimates set to zero.</p>')
    table('accuracy')
    for key in ['observed','ridge','xgb']:
        draw(d,key,d[key].str[0].map(dict(A='#008866',B='#de9423',C='#90be49',D='#427cb0',E='#785592')))
        figure(key,key,'Green tropical · orange dry · lime temperate · blue continental · purple polar. Full subtype pairs are in the confusion tables.','maps')
    html.append('<h2>03 · Which regions emerge without the rules?</h2><p>ARI measures partition agreement adjusted for chance. NMI measures shared information. Higher values mean closer agreement. Compare against observed climate clustering and check whether changing seed or dropping blocks changes the partition.</p>')
    table('agreement')
    c=pd.read_csv(folder/'clusters.csv')
    for key in c.columns[3:]:
        draw(c,key,c[key],cmap='turbo')
        figure(key,key,'Colors distinguish clusters within this map only. Use the overlap counts to identify their climate composition.','overlap-'+key)
    population=pd.read_csv(folder/'coverage.csv')
    draw(population,'Sample retention',population.included.map({True:'#139184',False:'#dc5232'}))
    figure('retention','Which locations were excluded?',f'Orange marks excluded cells. Retained {population.included.mean():.1%} of {len(population):,} candidates. See retention.csv for class and continent counts.','coverage')
    draw(d,'Longitude sectors',d.fold,cmap='tab10')
    figure('sectors','Five spatial holdouts','Each color corresponds to one test sector. The 100 km exclusion buffer applies separately to each split.','maps')
    regional=pd.read_csv(folder/'scores.csv')
    for var in ['mean','annual']:
        tab=regional[(regional.metric=='r2')&(regional.variable==var)&regional.run.str.startswith('continent-')]
        tab.pivot(index='region',columns='run',values='value').plot.bar(figsize=(11,5))
        figure('regions-'+var,var+' · continental R²','Global pools held-out predictions. Individual continent scores use local variance, so a narrow range can lower R².','scores')
    for method in ['ridge','xgb']:
        a=s[s.run=='fold-'+method+'-AE'].set_index('variable').iloc[:24]
        b=s[s.run=='fold-'+method+'-geo'].set_index('variable').loc[a.index]
        plt.figure(figsize=(11,4))
        plt.vlines(a.index,a.low,a.high,color='#009282')
        plt.scatter(a.index,a.value,label='AE')
        plt.scatter(a.index,b.value,label='Geography')
        plt.legend()
        figure('interval-'+method,method+' · spatial uncertainty',f'AE exceeds geography on {(a.value>b.value).sum()} of 24 targets. Bars show 95% spatial bootstrap intervals for AE R². These comparisons are descriptive.','scores')
    codes=sorted(set(d.observed)|set(d.ridge)|set(d.xgb))
    for name in ['observed','ridge','xgb']:
        draw(d,name,pd.Categorical(d[name],categories=codes).codes,cmap='turbo',vmin=-.5,vmax=len(codes)-.5)
        plt.colorbar(ticks=range(len(codes))).ax.set_yticklabels(codes,fontsize=7)
        figure('full-'+name,name+' · full classes','Shared class colors across the three maps.','maps')
        if name!='observed':
            wrong=d[name]!=d.observed
            draw(d,name,np.where(wrong,'#dc5232','#bcd5dc'))
            figure('errors-'+name,name+' · classification errors',f'Orange marks the {wrong.mean():.1%} of retained cells with a different full class. thresholds.csv gives signed distances to rule boundaries.','maps')
    beck=pd.read_csv(folder/'beck.csv')
    valid=beck.beck.notna()
    html.append(f'<p>Published Beck map (1991–2020, 1 km, modal class per cell) covers {valid.mean():.1%} of retained cells. WorldClim reference agreement there is {(beck.observed[valid]==beck.beck[valid]).mean():.1%}. Differences include period and resolution.</p>')
    era=pd.read_csv(folder/'sensitivity.csv')
    era=era[(era.region=='global')&(era.metric=='r2')&era.variable.isin(['mean','annual'])]
    html.append('<h3>ERA5-Land period sensitivity</h3><p>Annual temperature mean and precipitation total R² on shared sites, 1971–2000 versus 1991–2020.</p>'+era.round(3).to_html(index=False))
    for path in sorted(folder.glob('*.csv')):
        if not path.name.startswith(('confusion-fold','overlap-')):
            continue
        counts=pd.read_csv(path,index_col=0)
        shares=counts.div(counts.sum(axis=1),axis=0)
        plt.figure(figsize=(9,7))
        plt.imshow(shares,aspect='auto',vmin=0,vmax=1,cmap='Blues')
        plt.xticks(range(len(counts.columns)),counts.columns,rotation=90)
        plt.yticks(range(len(counts)),counts.index)
        plt.colorbar()
        figure(path.stem,path.stem,'Each row is one reference climate. Dark cells show where its samples concentrate across predicted classes or cluster IDs. CSV contains counts.',path.stem)
    html.append('<h2>Individual files</h2><nav>')
    for path in sorted(folder.glob('*.csv')):
        html.append(f'<a href="{path.name}">{path.name}</a><br>')
    (folder/'index.html').write_text('\n'.join(html)+'</nav>',encoding='utf8')
