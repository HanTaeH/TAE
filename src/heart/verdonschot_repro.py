import pandas as pd, numpy as np, scanpy as sc, anndata as ad, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import adjusted_rand_score as ARI
M=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE141910_voom_ensembl.parquet').dropna(subset=['sym']).groupby('sym').mean()
meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_meta.csv',index_col=0)
S=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_marker_scores.csv',index_col=0)
keep=meta[(meta.etiology.str.startswith('Dilated'))&(meta.race=='Caucasian')].index
X=M[keep]; print('n',len(keep))
lin=2**X
disp=lin.var(1)/lin.mean(1)
def cluster(genes,res=None,k=10,npc=10,target=3,seed=0):
    a=ad.AnnData(X.loc[genes].T.values.astype(float))
    sc.pp.scale(a); sc.tl.pca(a,n_comps=npc,random_state=seed); sc.pp.neighbors(a,n_neighbors=k,random_state=seed)
    if res is None:
        lo,hi=0.05,3.0
        for _ in range(30):
            r=(lo+hi)/2; sc.tl.leiden(a,resolution=r,random_state=seed,flavor='igraph',n_iterations=2)
            n=a.obs.leiden.nunique()
            if n==target: break
            if n<target: lo=r
            else: hi=r
    else: sc.tl.leiden(a,resolution=res,random_state=seed,flavor='igraph',n_iterations=2)
    return a.obs.leiden.astype(int).values
hvg=disp.sort_values(ascending=False).index[:2000]
lab=pd.Series(cluster(hvg),index=keep)
print(lab.value_counts())
d=pd.DataFrame({'cl':lab,'sex':meta.loc[keep,'Sex'],'age':meta.loc[keep,'age'].astype(float)}).join(S)
print(pd.crosstab(d.cl,d.sex,normalize='index').round(2)); print(d.groupby('cl').mean(numeric_only=True).round(2))
mk={'C1up':['PPTC7','CCDC141','IPO7','ANKRD32','TXLNB'],'C2up':['SLC2A10','KIRREL','ANO1','AFAP1','IGFBP5'],'C3up':['PFDN5','NENF','PFDN2','RPS11','PSME2'],
    'C1dn':['DOK1','C19orf10','RAB34','SLC50A1','ABHD14B'],'C2dn':['RPS4Y1','EIF1AY','USP9Y','TUBA3D','DDX3Y'],'C3dn':['RASSF8','CYP2U1','PPFIA1','KANSL1L','KRIT1']}
z=X.sub(X.mean(1),axis=0).div(X.std(1),axis=0)
ms=pd.DataFrame({k:z.loc[[g for g in v if g in z.index]].mean() for k,v in mk.items()})
print({k:[g for g in v if g not in z.index] for k,v in mk.items()})
print(ms.groupby(lab).mean().round(2))
# stability across settings
alts={}
for k in [5,10,15,20]:
  for npc in [5,10,20]:
    alts[(k,npc)]=cluster(hvg,k=k,npc=npc)
print('ARI vs default', {kk:round(ARI(lab,v),2) for kk,v in alts.items()})
lab.to_csv('/tmp/claude-0/heart/verdonschot_repro_labels.csv'); ms.to_csv('/tmp/claude-0/heart/verdonschot_marker_scores.csv')
pd.Series(hvg).to_csv('/tmp/claude-0/heart/hvg2000.csv')
print('sex genes in hvg',[g for g in hvg if g in ['XIST','RPS4Y1','DDX3Y','KDM5D','EIF1AY','USP9Y','UTY','TSIX','NLGN4Y','ZFY','TXLNGY']])
