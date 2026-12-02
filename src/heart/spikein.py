import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
exec(open('/tmp/claude-0/heart/src/test_null.py').read().split('hvg=disp.sort_values')[0])
from sklearn.metrics import adjusted_rand_score as ARI
hvg=disp.sort_values(ascending=False).index[:2000]
Xh=X.loc[hvg]
def resid(Xm,C):
    Z=np.c_[np.ones(len(keep)),((C.loc[keep]-C.loc[keep].mean())/C.loc[keep].std()).values]
    B,*_=np.linalg.lstsq(Z,Xm.T.values,rcond=None); return pd.DataFrame((Xm.T.values-Z@B).T,index=Xm.index,columns=Xm.columns)
rng=np.random.default_rng(7); res=[]
sd=Xh.std(1)
for frac_genes in [0.1,0.25]:
  for d in [0.25,0.5,1.0,1.5]:
    for rep in range(10):
        lab=rng.integers(0,3,len(keep)); genes=rng.choice(hvg,int(frac_genes*len(hvg)),replace=False)
        eff=rng.normal(0,1,(len(genes),3))*d
        Xs=Xh.copy(); Xs.loc[genes]=Xs.loc[genes].values+(eff[:,lab]*sd.loc[genes].values[:,None])
        l0=cluster(list(hvg),Xm=Xs); la=cluster(list(hvg),Xm=resid(Xs,S))
        res.append({'frac':frac_genes,'d':d,'rep':rep,'ARI_raw':ARI(lab,l0),'ARI_adj':ARI(lab,la),'BA_comp':metrics(l0,S)[0]})
    print(pd.DataFrame(res).groupby(['frac','d']).mean().round(2),flush=True)
R=pd.DataFrame(res); R.to_csv('/tmp/claude-0/heart/spikein.csv')
print(R.groupby(['frac','d']).agg(['mean','min']).round(2))
