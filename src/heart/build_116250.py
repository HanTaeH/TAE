import pandas as pd, numpy as np, gzip
R=pd.read_csv('/mnt/project-files/heart-data/raw/GSE116250_rpkm.txt.gz',sep='\t')
R=R.drop(columns='Gene').groupby('Common_name').sum()
E=np.log2(R+1); E=E[(R>1).mean(1)>0.2]
lines=gzip.open('/mnt/project-files/heart-data/raw/GSE116250_series_matrix.txt.gz','rt').read().split('\n')
title=[x.strip('"') for x in [l for l in lines if l.startswith('!Sample_title')][0].split('\t')[1:]]
meta=pd.DataFrame(index=title)
for l in lines:
    if l.startswith('!Sample_characteristics_ch1'):
        v=[x.strip('"') for x in l.split('\t')[1:]]; meta[v[0].split(':')[0]]=[x.split(': ',1)[1] for x in v]
E=E[[c for c in E.columns if c in meta.index]]
E.to_parquet('/mnt/project-files/heart-data/processed/GSE116250_log2rpkm.parquet'); meta.to_csv('/mnt/project-files/heart-data/processed/GSE116250_meta.csv')
mk=pd.read_csv('/mnt/project-files/heart-data/reference/markers.csv',index_col=0).iloc[:,0].str.split(',')
z=E.sub(E.mean(1),axis=0).div(E.std(1)+1e-9,axis=0)
S=pd.DataFrame({k:z.loc[[g for g in v if g in z.index]].mean() for k,v in mk.items()})
S.to_csv('/mnt/project-files/heart-data/processed/GSE116250_marker_scores.csv')
print(E.shape, meta.disease.value_counts().to_dict(), {k:sum(g in z.index for g in v) for k,v in mk.items()})
print(S.groupby(meta.disease).mean().round(2))
