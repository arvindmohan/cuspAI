import numpy as np

MONTHS = [f'{v}{m:02}' for v in 'tp' for m in range(1,13)]


def stats(x, lat):
    t,p = np.split(x,2,axis=1)
    apr = (np.arange(12)>=3)&(np.arange(12)<9)
    delta=t[:,apr].sum(1)-t[:,~apr].sum(1)
    summer=apr == ((delta>0)|((delta==0)&(np.asarray(lat)>=0)))[:,None]
    s,w = (p[mask].reshape(-1,6) for mask in (summer,~summer))
    return dict(mean=t.mean(1), cold=t.min(1), hot=t.max(1),
                amplitude=np.ptp(t,axis=1), warm=(t>10).sum(1),
                annual=p.sum(1), dry=p.min(1), sd=s.min(1), sw=s.max(1),
                wd=w.min(1), ww=w.max(1), summer=s.sum(1), winter=w.sum(1))


def classify(x, lat):
    a=stats(x,lat)
    mean,c,h,n,r,d,s,w=[a[k] for k in 'mean cold hot warm annual dry summer winter'.split()]
    threshold=20*mean+np.select([w>=.7*r,s>=.7*r],[0,280],140)
    desert=np.where(r<threshold/2,'BW','BS')
    arid=np.char.add(desert,np.where(mean>=18,'h','k'))
    tropical=np.select([d>=60,d>=100-r/25],['Af','Am'],'Aw')
    ds=(a['sd']<40)&(3*a['sd']<a['ww'])
    dw=10*a['wd']<a['sw']
    season=np.select([ds&(~dw|(s<w)),dw],['s','w'],'f')
    heat=np.select([h>=22,n>=4,c< -38],['a','b','d'],'c')
    mid=np.char.add(np.char.add(np.where(c>0,'C','D'),season),heat)
    return np.select([r<threshold,c>=18,h<=10],
                     [arid,tropical,np.where(h>0,'ET','EF')],mid)
