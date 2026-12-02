import pandas as pd, numpy as np, gzip, io, json, scanpy as sc, anndata as ad, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score as BA, adjusted_rand_score as ARI
# --- build GSE57338
ann=pd.read_csv('/mnt/project-files/heart-data/raw/GPL11532.annot.gz',sep='\t',skiprows=27,usecols=['ID','Gene symbol'],dtype=str).dropna()
ann=ann[~ann['Gene symbol'].str.contains('///')]
lines=gzip.open('/mnt/project-files/heart-data/raw/GSE57338_series_matrix.txt.gz','rt').read().split('\n')
b=[i for i,l in enumerate(lines) if l.startswith('!series_matrix_table_begin')][0]; e=[i for i,l in enumerate(lines) if l.startswith('!series_matrix_table_end')][0]
E=pd.read_csv(io.StringIO('\n'.join(lines[b+1:e])),sep='\t',index_col=0); E.index=E.index.astype(str)
gsm=[x.strip('"') for x in [l for l in lines if l.startswith('!Sample_geo_accession')][0].split('\t')[1:]]
meta=pd.DataFrame(index=gsm)
for l in lines:
    if l.startswith('!Sample_characteristics_ch1'):
        v=[x.strip('"') for x in l.split('\t')[1:]]; meta[v[0].split(':')[0]]=[x.split(': ',1)[1] for x in v]
E=E.join(ann.set_index('ID')).dropna(subset=['Gene symbol']).groupby('Gene symbol').mean()
E.to_parquet('/mnt/project-files/heart-data/processed/GSE57338_symbol.parquet'); meta.to_csv('/mnt/project-files/heart-data/processed/GSE57338_meta.csv')
print(E.shape, meta['disease status'].value_counts().to_dict())
mk=pd.read_csv('/mnt/project-files/heart-data/reference/markers.csv',index_col=0).iloc[:,0].str.split(',')
z=E.sub(E.mean(1),axis=0).div(E.std(1)+1e-9,axis=0)
S=pd.DataFrame({k:z.loc[[g for g in v if g in z.index]].mean() for k,v in mk.items() if k!='NEUR'})
print('markers found',{k:sum(g in z.index for g in v) for k,v in mk.items()})
S.to_csv('/mnt/project-files/heart-data/processed/GSE57338_marker_scores.csv')
print(S.groupby(meta['disease status']).mean().round(2))
keep=meta[meta['disease status']=='idiopathic dilated CMP'].index
X=E[keep]; disp=(2**X).var(1)/(2**X).mean(1)
def cluster(genes,Xm,k=10,npc=10,target=3,seed=0):
    a=ad.AnnData(Xm.loc[genes].T.values.astype(float)); sc.pp.scale(a); sc.tl.pca(a,n_comps=npc,random_state=seed); sc.pp.neighbors(a,n_neighbors=k,random_state=seed)
    lo,hi=0.05,4.0
    for _ in range(40):
        r=(lo+hi)/2; sc.tl.leiden(a,resolution=r,random_state=seed,flavor='igraph',n_iterations=2); n=a.obs.leiden.nunique()
        if n==target: break
        lo,hi=(r,hi) if n<target else (lo,r)
    return a.obs.leiden.astype(int).values
def metrics(lab,C):
    Z=(C.loc[keep]-C.loc[keep].mean())/C.loc[keep].std()
    if pd.Series(lab).value_counts().min()<5: return np.nan,np.nan
    pr=cross_val_predict(LogisticRegression(max_iter=2000),Z.values,lab,cv=StratifiedKFold(5,shuffle=True,random_state=0))
    oh=pd.get_dummies(lab).values.astype(float); A=np.c_[np.ones(len(Z)),Z.values]
    beta,*_=np.linalg.lstsq(A,oh,rcond=None); res=oh-A@beta; r2=1-(res**2).sum(0)/((oh-oh.mean(0))**2).sum(0)
    return BA(lab,pr), float(np.average(r2,weights=oh.sum(0)))
def resid(Xm,C):
    Z=np.c_[np.ones(len(keep)),((C.loc[keep]-C.loc[keep].mean())/C.loc[keep].std()).values]
    B,*_=np.linalg.lstsq(Z,Xm.T.values,rcond=None); return pd.DataFrame((Xm.T.values-Z@B).T,index=Xm.index,columns=Xm.columns)
out={'n':len(keep)}
# (a) de novo same pipeline
hvg=list(disp.sort_values(ascending=False).index[:2000])
lab=cluster(hvg,X); out['denovo_sizes']=pd.Series(lab).value_counts().to_dict()
out['denovo_BA_R2']=metrics(lab,S); out['denovo_ARI_adj']=ARI(lab,cluster(hvg,resid(X.loc[hvg],S)))
out['denovo_cluster_scores']=S.loc[keep].groupby(lab).mean().round(2).to_dict()
# (b) project MAGNet clusters: nearest centroid on MAGNet HVGs (z within cohort)
M=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE141910_voom_ensembl.parquet').dropna(subset=['sym']).groupby('sym').mean()
mlab=pd.read_csv('/tmp/claude-0/heart/verdonschot_repro_labels.csv',index_col=0).iloc[:,0]
mh=pd.read_csv('/tmp/claude-0/heart/hvg2000.csv',index_col=0).iloc[:,0]
cg=[g for g in mh if g in X.index]
Mz=M.loc[cg,mlab.index]; Mz=Mz.sub(Mz.mean(1),axis=0).div(Mz.std(1),axis=0)
cent=Mz.T.groupby(mlab.values).mean()
Xz=X.loc[cg]; Xz=Xz.sub(Xz.mean(1),axis=0).div(Xz.std(1),axis=0)
cor=pd.DataFrame({c:Xz.corrwith(cent.loc[c]) for c in cent.index})
plab=cor.idxmax(1).values; out['proj_genes']=len(cg); out['proj_sizes']={ {0:'C3유사',1:'C1유사',2:'C2유사'}[k]:int(v) for k,v in pd.Series(plab).value_counts().items()}
out['proj_BA_R2']=metrics(plab,S)
out['proj_cluster_scores']=S.loc[keep].groupby(pd.Series(plab).map({0:'C3유사',1:'C1유사',2:'C2유사'}).values).mean().round(2).to_dict()
# projection after composition adjustment of GSE57338 and MAGNet
Sm=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_marker_scores.csv',index_col=0).drop(columns=['NEUR'])
def resid2(Xm,C,ids):
    Z=np.c_[np.ones(len(ids)),((C.loc[ids]-C.loc[ids].mean())/C.loc[ids].std()).values]
    B,*_=np.linalg.lstsq(Z,Xm.T.values,rcond=None); return pd.DataFrame((Xm.T.values-Z@B).T,index=Xm.index,columns=Xm.columns)
Xa=resid2(X.loc[cg],S,keep); Xa=Xa.sub(Xa.mean(1),axis=0).div(Xa.std(1),axis=0)
cor_a=pd.DataFrame({c:Xa.corrwith(cent.loc[c]) for c in cent.index}); out['proj_ARI_after_adj']=ARI(plab,cor_a.idxmax(1).values)
out['proj_maxcor_median_raw']=float(cor.max(1).median()); out['proj_maxcor_median_adj']=float(cor_a.max(1).median())
# centroid differences explained by composition: correlate centroid gene vectors with cell-type specificity (log ref)
# (c) null for de novo
spec=pd.read_csv('/mnt/project-files/heart-data/reference/reichart_LV_celltype_specificity.csv',index_col=0)
g=spec.index.intersection(X.index); dom=spec.loc[g].idxmax(1).fillna('NA'); mx=spec.loc[g].max(1).fillna(0); lvl=X.loc[g].mean(1)
bins=dom+'_'+pd.qcut(mx.rank(method='first'),3,labels=False).astype(str)+'_'+pd.qcut(lvl,3,labels=False).astype(str)
hv=[x for x in hvg if x in g]; nonref=[x for x in hvg if x not in g]; need=bins.loc[hv].value_counts(); nonpool=[x for x in X.index if x not in g]
rng=np.random.default_rng(1); null=[]
for i in range(200):
    pick=[]
    for bb,n in need.items():
        cand=bins.index[bins==bb]; pick+=list(rng.choice(cand,min(n,len(cand)),replace=False))
    pick+=list(rng.choice(nonpool,min(len(nonref),len(nonpool)),replace=False))
    m=metrics(cluster(pick,X),S); null.append({'overlap':len(set(pick)&set(hvg))/len(pick),'BA':m[0],'R2':m[1]})
N=pd.DataFrame(null); N.to_csv('/tmp/claude-0/heart/gse57338_null.csv')
for k,o in [('BA',out['denovo_BA_R2'][0]),('R2',out['denovo_BA_R2'][1])]:
    v=N[k].dropna(); out[f'null_{k}']={'median':float(v.median()),'q05':float(v.quantile(.05)),'q95':float(v.quantile(.95)),'p_ge':float((1+(v>=o).sum())/(1+len(v))),'p_le':float((1+(v<=o).sum())/(1+len(v)))}
out['null_overlap']=float(N.overlap.mean())
json.dump(out,open('/tmp/claude-0/heart/report_gse57338.json','w'),indent=1,default=float,ensure_ascii=False); print(json.dumps(out,indent=1,default=float,ensure_ascii=False))
