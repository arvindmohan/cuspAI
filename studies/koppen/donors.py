"""Reusable donor geometry and normalized ridge sufficient statistics."""
import numpy as np
from scipy.spatial import cKDTree
from xgboost import XGBRegressor


class Neighbors:
    def __init__(self, spaces, pool):
        self.data={key:values[pool] for key,values in spaces.items()}
        self.trees={key:cKDTree(x) for key,x in self.data.items()}
        self.spaces=spaces
        self.squared={k:np.sum(x*x,axis=1) for k,x in self.data.items()}

    def query(self, site, n):
        ranks={}
        distances={}
        for key,tree in self.trees.items():
            point=self.spaces[key][site]
            _,idx=tree.query(point,k=min(n,tree.n))
            ranks[key]=np.atleast_1d(idx)
            # S8 needs all AE distances. The other two are also reported for
            # weighted and full-pool comparisons without constructing N² arrays.
            x=self.data[key]
            square=self.squared[key]
            distances[key]=np.sqrt(np.maximum(0,square+point@point-2*(x@point)))
        distances['S2']=12742*np.arcsin(np.minimum(1,distances['S2']/2))
        distances['S7']=np.clip(distances['S7']**2/2,0,2)
        return distances,ranks


class DonorFit:
    def __init__(self,x,y,rows,model,penalty):
        self.x,self.y,self.rows,self.model,self.penalty=x,y,rows,model,penalty
        self.reusable={}
        if model=='ridge':
            # One empirical moment matrix per site, for [1, features, target].
            self.moments=np.empty((len(rows),x.shape[1]+2,x.shape[1]+2))
            for start in range(0,len(rows),1024):
                idx=rows[start:start+1024]
                a=np.concatenate([np.ones((*idx.shape,1)),x[idx],y[idx,None]],axis=2)
                self.moments[start:start+len(idx)]=a.transpose(0,2,1)@a/idx.shape[1]

    def predict(self,idx,w,test,key):
        if key is not None and key in self.reusable:
            fit=self.reusable[key]
        elif self.model=='ridge':
            if len(idx)==len(self.rows):
                moment=np.tensordot(w/w.sum(),self.moments,axes=1)
            else:
                moment=np.tensordot(w/w.sum(),self.moments[idx],axes=1)
            mean=moment[0,1:]
            cov=moment[1:,1:]-np.outer(mean,mean)
            scale=np.sqrt(np.maximum(0,np.diag(cov)[:-1]))
            scale[scale<1e-10]=1
            gram=cov[:-1,:-1]/np.outer(scale,scale)
            coef=np.linalg.solve(gram+self.penalty*np.eye(len(scale)),cov[:-1,-1]/scale)/scale
            fit=(coef,mean[-1]-mean[:-1]@coef)
        else:
            flat=self.rows[idx].ravel()
            weights=np.repeat(w/w.mean(),self.rows.shape[1])
            fit=XGBRegressor(n_estimators=150,max_depth=5,learning_rate=.06,
                             tree_method='hist',random_state=42,n_jobs=1)
            fit.fit(self.x[flat],self.y[flat],sample_weight=weights)
        if key is not None:
            self.reusable[key]=fit
        if self.model=='ridge':
            return test@fit[0]+fit[1]
        return fit.predict(test)
