import pandas as pd, glob, gzip, re, numpy as np, tiledbsoma as soma
fs=sorted(glob.glob('/tmp/claude-0/heart/gse141910/*.csv.gz'))
cols={}
for f in fs:
    d=pd.read_csv(f,index_col=0); gsm=f.split('/')[-1].split('_')[0]; cols[gsm]=d.iloc[:,0]
M=pd.DataFrame(cols)
# metadata
lines=[l.decode().rstrip('\n').split('\t') for l in gzip.open('/mnt/project-files/heart-data/raw/GSE141910_series_matrix.txt.gz')]
meta={}
gsm=[x.strip('"') for x in next(l for l in lines if l[0]=='!Sample_geo_accession')[1:]]
title=[x.strip('"') for x in next(l for l in lines if l[0]=='!Sample_title')[1:]]
meta=pd.DataFrame({'gsm':gsm,'title':title})
for l in lines:
    if l[0]=='!Sample_characteristics_ch1':
        v=[x.strip('"') for x in l[1:]]; k=v[0].split(':')[0]
        meta[k]=[x.split(': ',1)[1] if ': ' in x else np.nan for x in v]
meta=meta.set_index('gsm')
ctx=soma.SOMATileDBContext(tiledb_config={'vfs.s3.region':'us-west-2','vfs.s3.no_sign_request':'true'})
var=soma.DataFrame.open('s3://cellxgene-census-public-us-west-2/cell-census/2025-01-30/soma/census_data/homo_sapiens/ms/RNA/var',context=ctx).read(column_names=['feature_id','feature_name']).concat().to_pandas()
mp=var.set_index('feature_id').feature_name
M['sym']=mp.reindex(M.index).values
print('mapped',M.sym.notna().mean())
M.to_parquet('/mnt/project-files/heart-data/processed/GSE141910_voom_ensembl.parquet')
meta.to_csv('/mnt/project-files/heart-data/processed/GSE141910_meta.csv')
print(M.shape); print(meta.columns.tolist()); 
for c in meta.columns[1:]:
    if meta[c].nunique()<15: print(meta[c].value_counts().to_dict())
print(M.iloc[:,:-1].describe().T.describe())
