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
            note='Fraction of sampled subpixels with valid embeddings.'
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
    html.append('<h2>Individual files</h2><nav>')
    for path in sorted(folder.glob('*.csv')):
        html.append(f'<a href="{path.name}">{path.name}</a><br>')
    (folder/'index.html').write_text('\n'.join(html)+'</nav>',encoding='utf8')
