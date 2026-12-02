import pandas as pd, numpy as np, scanpy as sc, anndata as ad, warnings, sys, json; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score as BA, adjusted_rand_score as ARI
sys.path.insert(0,'/tmp/claude-0/heart/src')
M=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE141910_voom_ensembl.parquet').dropna(subset=['sym']).groupby('sym').mean()
meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_meta.csv',index_col=0)
S=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_marker_scores.csv',index_col=0).drop(columns=['NEUR'])
P=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_nnls_props.csv',index_col=0).drop(columns=['NEUR'])
spec=pd.read_csv('/mnt/project-files/heart-data/reference/reichart_LV_celltype_specificity.csv',index_col=0)
keep=meta[(meta.etiology.str.startswith('Dilated'))&(meta.race=='Caucasian')].index
X=M[keep]; sex=(meta.loc[keep,'Sex']=='Female').astype(float).values
lin=2**X; disp=lin.var(1)/lin.mean(1)
def cluster(genes,Xm=X,k=10,npc=10,target=3,seed=0):
    a=ad.AnnData(Xm.loc[genes].T.values.astype(float)); sc.pp.scale(a); sc.tl.pca(a,n_comps=npc,random_state=seed); sc.pp.neighbors(a,n_neighbors=k,random_state=seed)
    lo,hi=0.05,4.0
    for _ in range(40):
        r=(lo+hi)/2; sc.tl.leiden(a,resolution=r,random_state=seed,flavor='igraph',n_iterations=2); n=a.obs.leiden.nunique()
        if n==target: break
        lo,hi=(r,hi) if n<target else (lo,r)
    return a.obs.leiden.astype(int).values
def metrics(lab,C):
    Z=(C.loc[keep]-C.loc[keep].mean())/C.loc[keep].std()
    ok=pd.Series(lab).value_counts(); 
    if ok.min()<5: return np.nan,np.nan
    pr=cross_val_predict(LogisticRegression(max_iter=2000,C=1.0),Z.values,lab,cv=StratifiedKFold(5,shuffle=True,random_state=0))
    oh=pd.get_dummies(lab).values.astype(float); A=np.c_[np.ones(len(Z)),Z.values]
    beta,*_=np.linalg.lstsq(A,oh,rcond=None); res=oh-A@beta
    r2=1-(res**2).sum(0)/((oh-oh.mean(0))**2).sum(0)
    return BA(lab,pr), float(np.average(r2,weights=oh.sum(0)))
hvg=disp.sort_values(ascending=False).index[:2000]
lab=cluster(hvg)
out={'n':len(keep),'sizes':pd.Series(lab).value_counts().to_dict()}
out['obs_scores']=metrics(lab,S); out['obs_nnls']=metrics(lab,P)
Csx=S.copy(); Csx['sex']=meta.Sex.eq('Female').astype(float)
out['obs_scores_plus_sex']=metrics(lab,Csx)
out['sex_only_R2']=metrics(lab,pd.DataFrame({'sex':meta.Sex.eq('Female').astype(float)}))
print(out,flush=True)
# matched null
g=spec.index.intersection(X.index)
dom=spec.loc[g].idxmax(1); mx=spec.loc[g].max(1)
lvl=X.loc[g].mean(1)
bins=dom+'_'+pd.qcut(mx,3,labels=False).astype(str)+'_'+pd.qcut(lvl,3,labels=False).astype(str)
hv=[x for x in hvg if x in g]; nonref=[x for x in hvg if x not in g]
need=bins.loc[hv].value_counts()
pool=bins
rng=np.random.default_rng(1); null=[]; nonpool=[x for x in X.index if x not in g]
for i in range(200):
    pick=[]
    for b,n in need.items():
        cand=pool.index[pool==b]; pick+=list(rng.choice(cand,min(n,len(cand)),replace=False))
    pick+=list(rng.choice(nonpool,len(nonref),replace=False))
    l=cluster(pick); m1=metrics(l,S); m2=metrics(l,P)
    ov=len(set(pick)&set(hvg))/len(pick); null.append({'overlap':ov,'BA_s':m1[0],'R2_s':m1[1],'BA_p':m2[0],'R2_p':m2[1]})
    if i%20==0: print(i,null[-1],flush=True)
N=pd.DataFrame(null); N.to_csv('/mnt/project-files/heart-data/results_null_draws.csv' if False else '/tmp/claude-0/heart/null2_draws.csv')
for k,o in [('BA_s',out['obs_scores'][0]),('R2_s',out['obs_scores'][1]),('BA_p',out['obs_nnls'][0]),('R2_p',out['obs_nnls'][1])]:
    v=N[k].dropna(); out[f'null_{k}']={'median':float(v.median()),'q05':float(v.quantile(.05)),'q95':float(v.quantile(.95)),'p_obs_ge':float((1+(v>=o).sum())/(1+len(v))),'p_obs_le':float((1+(v<=o).sum())/(1+len(v)))}
# composition-adjusted reclustering
def resid(Xm,C):
    Z=np.c_[np.ones(len(keep)),((C.loc[keep]-C.loc[keep].mean())/C.loc[keep].std()).values]
    B,*_=np.linalg.lstsq(Z,Xm.T.values,rcond=None); return pd.DataFrame((Xm.T.values-Z@B).T,index=Xm.index,columns=Xm.columns)
Xa=resid(X.loc[hvg],S); la=cluster(hvg,Xm=Xa); out['ARI_adj_scores']=ARI(lab,la)
Xb=resid(X.loc[hvg],Csx); lb=cluster(hvg,Xm=Xb); out['ARI_adj_scores_sex']=ARI(lab,lb)
Xc=resid(X.loc[hvg],pd.DataFrame({'sex':meta.Sex.eq('Female').astype(float)})); lc=cluster(hvg,Xm=Xc); out['ARI_adj_sex_only']=ARI(lab,lc)
# seed stability of observed
out['ARI_seeds']=[ARI(lab,cluster(hvg,seed=s)) for s in range(1,6)]
json.dump(out,open('/tmp/claude-0/heart/report_verdonschot_null2.json','w'),indent=1,default=float); print(json.dumps(out,indent=1,default=float))
