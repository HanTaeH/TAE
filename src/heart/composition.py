import pandas as pd, numpy as np
from scipy.optimize import nnls
R=pd.read_parquet('/mnt/project-files/heart-data/reference/reichart_LV_pseudobulk_sums.parquet')
rm=pd.read_csv('/mnt/project-files/heart-data/reference/reichart_LV_pseudobulk_meta.csv',index_col=0)
rm=rm[rm.cell_type!='unknown']; R=R.loc[rm.index]
R=R.T.groupby(level=0).sum().T
cpm=R.div(R.sum(1),axis=0)*1e6
ref=cpm.groupby(rm.cell_type).mean().T  # gene x celltype
short={'cardiac muscle cell':'CM','fibroblast of cardiac tissue':'FB','endothelial cell':'EC','mural cell':'MURAL','myeloid cell':'MYE','lymphocyte':'LYM','mast cell':'MAST','adipocyte':'ADIPO','cardiac neuron':'NEUR'}
ref=ref.rename(columns=short)
# true donor composition from all LV nuclei
obs=pd.read_parquet('/tmp/claude-0/heart/reichart_obs.parquet')
for c in ['cell_type','disease','tissue','donor_id']: obs[c]=obs[c].astype(str)
o=obs[(obs.tissue=='heart left ventricle')&obs.disease.isin(['dilated cardiomyopathy','normal'])&(obs.cell_type!='unknown')]
tc=pd.crosstab(o.donor_id,o.cell_type,normalize='index').rename(columns=short)
tc['disease']=o.groupby('donor_id').disease.first()
tc.to_csv('/mnt/project-files/heart-data/reference/reichart_LV_true_composition.csv')
print(tc.groupby('disease').mean().round(3))
# specificity & markers
spec=ref.div(ref.sum(1),axis=0)
ref.to_csv('/mnt/project-files/heart-data/reference/reichart_LV_celltype_meanCPM.csv')
spec.to_csv('/mnt/project-files/heart-data/reference/reichart_LV_celltype_specificity.csv')
M=pd.read_parquet('/mnt/project-files/heart-data/processed/GSE141910_voom_ensembl.parquet')
M=M.dropna(subset=['sym']).groupby('sym').mean()
common=ref.index.intersection(M.index)
markers={}
for ct in ref.columns:
    s=spec.loc[common,ct]; e=ref.loc[common,ct]
    cand=s[(e>20)&(s>0.6)].sort_values(ascending=False)
    markers[ct]=list(cand.index[:40])
print({k:len(v) for k,v in markers.items()}); print({k:v[:8] for k,v in markers.items()})
pd.Series({k:','.join(v) for k,v in markers.items()}).to_csv('/mnt/project-files/heart-data/reference/markers.csv')
z=M.sub(M.mean(1),axis=0).div(M.std(1)+1e-9,axis=0)
score=pd.DataFrame({k:z.loc[v].mean() for k,v in markers.items() if len(v)>=5})
# NNLS on linear scale with marker union
mg=sorted(set(sum(markers.values(),[])))
A=ref.loc[mg].values; A=A/A.sum(0)  # column normalize? keep CPM scale
A=ref.loc[mg].values
Y=2**M.loc[mg]
prop={}
for s in Y.columns:
    w,_=nnls(np.log1p(A)*0+A, Y[s].values/Y[s].values.sum()*A.sum()/A.shape[1]) 
    prop[s]=w/w.sum()
prop=pd.DataFrame(prop,index=ref.columns).T
meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_meta.csv',index_col=0)
score.to_csv('/mnt/project-files/heart-data/processed/GSE141910_marker_scores.csv'); prop.to_csv('/mnt/project-files/heart-data/processed/GSE141910_nnls_props.csv')
print(prop.groupby(meta.etiology).mean().round(3)); print(score.groupby(meta.etiology).mean().round(2))
print(pd.concat([score.add_prefix('s_'),prop.add_prefix('p_')],axis=1).corr().loc[[f's_{c}' for c in score.columns],[f'p_{c}' for c in score.columns]].round(2))
