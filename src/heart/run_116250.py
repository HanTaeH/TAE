import sys, json, pandas as pd, numpy as np; sys.path.insert(0,'/tmp/claude-0/heart/src'); import geneset_cc as G
from sklearn.metrics import adjusted_rand_score as ARI
E=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE116250_log2rpkm.parquet'); meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE116250_meta.csv',index_col=0)
S=pd.read_csv('/mnt/project-files/heart-data/processed/GSE116250_marker_scores.csv',index_col=0).drop(columns=['NEUR'])
def load(c):
    ids=meta.index[meta.disease!='non-failing'] if c=='HF' else meta.index[meta.disease=='dilated cardiomyopathy']
    return E[ids],S.loc[ids]
G.load=load
exec(open('/tmp/claude-0/heart/src/run_h2.py').read().split('P=[')[1].split(']\nres=[]')[0].join(['P=[',']']).replace('','') if False else '')
src=open('/tmp/claude-0/heart/src/run_h2.py').read()
P=eval('['+src.split('P=[')[1].split('\n]\n')[0]+']')
res=[]
seen=set()
for name,coh,genes,paper in P:
    key=tuple(genes)
    if key in seen: continue
    seen.add(key)
    o=G.run(name.split(' (')[0],genes,'HF',ndraw=300,reps=1000,nullreps=50,algo=('pam' if name.startswith('P7') else 'km')); res.append(o); print(json.dumps(o,ensure_ascii=False,default=float),flush=True)
pd.DataFrame(res).to_csv('/tmp/claude-0/heart/h2_116250.csv',index=False)
# Verdonschot projection onto DCM 37
M=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE141910_voom_ensembl.parquet').dropna(subset=['sym']).groupby('sym').mean()
mlab=pd.read_csv('/tmp/claude-0/heart/verdonschot_repro_labels.csv',index_col=0).iloc[:,0]; mh=pd.read_csv('/tmp/claude-0/heart/hvg2000.csv',index_col=0).iloc[:,0]
X,Sd=load('DCM'); cg=[g for g in mh if g in X.index]
Mz=M.loc[cg,mlab.index]; Mz=Mz.sub(Mz.mean(1),axis=0).div(Mz.std(1),axis=0); cent=Mz.T.groupby(mlab.values).mean()
Xz=X.loc[cg]; Xz=Xz.sub(Xz.mean(1),axis=0).div(Xz.std(1)+1e-9,axis=0)
cor=pd.DataFrame({c:Xz.corrwith(cent.loc[c]) for c in cent.index}); pl=cor.idxmax(1).map({0:'C3유사',1:'C1유사',2:'C2유사'})
Xa=G.resid(X.loc[cg],Sd); Xa=Xa.sub(Xa.mean(1),axis=0).div(Xa.std(1)+1e-9,axis=0)
cora=pd.DataFrame({c:Xa.corrwith(cent.loc[c]) for c in cent.index}); pla=cora.idxmax(1).map({0:'C3유사',1:'C1유사',2:'C2유사'})
out={'n_DCM':len(pl),'genes':len(cg),'sizes':pl.value_counts().to_dict(),'scores_by_cluster':Sd.groupby(pl).mean().round(2).to_dict(),'ARI_after_adj':ARI(pl,pla)}
out['BA_R2']=G.metrics(pl.values,Sd)
print(json.dumps(out,ensure_ascii=False,default=float)); json.dump(out,open('/tmp/claude-0/heart/verdonschot_116250.json','w'),ensure_ascii=False,default=float,indent=1)
