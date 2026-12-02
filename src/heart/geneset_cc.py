import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score as BA, adjusted_rand_score as ARI
spec=pd.read_csv('/mnt/project-files/heart-data/reference/reichart_LV_celltype_specificity.csv',index_col=0)
def load(cohort):
    if cohort=='MAGNet':
        M=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE141910_voom_ensembl.parquet').dropna(subset=['sym']).groupby('sym').mean()
        meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_meta.csv',index_col=0)
        S=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_marker_scores.csv',index_col=0)
        hf=meta.index[meta.etiology!='Non-Failing Donor']
    else:
        M=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE57338_symbol.parquet')
        meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE57338_meta.csv',index_col=0)
        S=pd.read_csv('/mnt/project-files/heart-data/processed/GSE57338_marker_scores.csv',index_col=0)
        hf=meta.index[meta['heart failure']=='yes']
    S=S.drop(columns=[c for c in ['NEUR'] if c in S]).loc[hf]
    return M[hf], S
def pam(Z,k,seed):
    rng=np.random.default_rng(seed); D=((Z[:,None,:]-Z[None,:,:])**2).sum(-1)**0.5
    med=rng.choice(len(Z),k,replace=False)
    for _ in range(50):
        l=D[:,med].argmin(1); new=med.copy()
        for c in range(k):
            m=np.where(l==c)[0]
            if len(m): new[c]=m[D[np.ix_(m,m)].sum(1).argmin()]
        if (new==med).all(): break
        med=new
    return D[:,med].argmin(1)
def consensus(Xg,k,reps=100,frac=0.8,seed=0,algo='km'):
    Z=((Xg.T-Xg.T.mean())/Xg.T.std()).fillna(0).values; n=len(Z); rng=np.random.default_rng(seed)
    co=np.zeros((n,n)); ind=np.zeros((n,n))
    for r in range(reps):
        idx=rng.choice(n,int(frac*n),replace=False)
        l=KMeans(k,n_init=3,random_state=r).fit_predict(Z[idx]) if algo=='km' else pam(Z[idx],k,r)
        same=(l[:,None]==l[None,:]).astype(float)
        co[np.ix_(idx,idx)]+=same; ind[np.ix_(idx,idx)]+=1
    C=np.divide(co,ind,out=np.zeros_like(co),where=ind>0); D=1-C; np.fill_diagonal(D,0)
    return fcluster(linkage(squareform(D,checks=False),'average'),k,'maxclust')-1
def metrics(lab,S):
    Z=(S-S.mean())/S.std()
    if pd.Series(lab).value_counts().min()<5: return np.nan,np.nan
    pr=cross_val_predict(LogisticRegression(max_iter=2000),Z.values,lab,cv=StratifiedKFold(5,shuffle=True,random_state=0))
    oh=pd.get_dummies(lab).values.astype(float); A=np.c_[np.ones(len(Z)),Z.values]
    b,*_=np.linalg.lstsq(A,oh,rcond=None); res=oh-A@b; r2=1-(res**2).sum(0)/((oh-oh.mean(0))**2).sum(0)
    return BA(lab,pr), float(np.average(r2,weights=oh.sum(0)))
def resid(Xg,S):
    Z=np.c_[np.ones(len(S)),((S-S.mean())/S.std()).values]; B,*_=np.linalg.lstsq(Z,Xg.T.values,rcond=None)
    return pd.DataFrame((Xg.T.values-Z@B).T,index=Xg.index,columns=Xg.columns)
def bins_for(X):
    g=spec.index.intersection(X.index); dom=spec.loc[g].idxmax(1).fillna('NA'); mx=spec.loc[g].max(1).fillna(0); lvl=X.loc[g].mean(1)
    return dom+'_'+pd.qcut(mx.rank(method='first'),3,labels=False).astype(str)+'_'+pd.qcut(lvl.rank(method='first'),3,labels=False).astype(str)
def run(name,genes,cohort,k=2,ndraw=300,reps=50,algo='km',nullreps=20):
    X,S=load(cohort); genes=[g for g in dict.fromkeys(genes) if g in X.index]
    lab=consensus(X.loc[genes],k,reps=reps,algo=algo); lab50=consensus(X.loc[genes],k,reps=50,algo=algo)
    o={'set':name,'cohort':cohort,'n':X.shape[1],'genes':len(genes),'k':k,'sizes':sorted(pd.Series(lab).value_counts().tolist())}
    o['BA'],o['R2']=metrics(lab,S); o['ARI_vs_50reps']=ARI(lab,lab50); o['reps']=reps; o['algo']=algo
    o['ARI_adj']=ARI(lab,consensus(resid(X.loc[genes],S),k,reps=reps,algo=algo))
    # top cell-type difference
    d=S.groupby(lab).mean(); o['max_diff_celltype']=(d.max()-d.min()).idxmax(); o['max_diff_SD']=float((d.max()-d.min()).max())
    B=bins_for(X); ing=[g for g in genes if g in B.index]; need=B.loc[ing].value_counts(); other=len(genes)-len(ing)
    nonref=[g for g in X.index if g not in B.index]; rng=np.random.default_rng(1); nb=[];nr=[]
    for i in range(ndraw):
        pick=[]
        for bb,n in need.items():
            cand=B.index[B==bb]; pick+=list(rng.choice(cand,min(n,len(cand)),replace=False))
        pick+=list(rng.choice(nonref,other,replace=False))
        l=consensus(X.loc[pick],k,reps=nullreps,seed=i,algo=algo); m=metrics(l,S); nb.append(m[0]); nr.append(m[1])
    nb=np.array(nb); nr=np.array(nr); nb=nb[~np.isnan(nb)]; nr=nr[~np.isnan(nr)]
    o['null_BA_med']=float(np.median(nb)); o['null_BA_q05']=float(np.quantile(nb,.05)); o['null_BA_q95']=float(np.quantile(nb,.95))
    o['p_BA_ge']=float((1+(nb>=o['BA']).sum())/(1+len(nb))); o['null_R2_med']=float(np.median(nr)); o['p_R2_ge']=float((1+(nr>=o['R2']).sum())/(1+len(nr)))
    return o
