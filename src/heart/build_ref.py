# Reichart 2022 DCM/ACM atlas (CELLxGENE Census 2025-01-30) -> per donor x cell type pseudobulk sums (LV, DCM+normal)
import numpy as np, pandas as pd, scipy.sparse as sp, tiledbsoma as soma, cellxgene_census
uri='s3://cellxgene-census-public-us-west-2/cell-census/2025-01-30/soma/'
ctx=soma.SOMATileDBContext(tiledb_config={'vfs.s3.region':'us-west-2','vfs.s3.no_sign_request':'true'})
obs=pd.read_parquet('/tmp/claude-0/heart/reichart_obs.parquet')
for c in ['cell_type','disease','donor_id','tissue']: obs[c]=obs[c].astype(str)
o=obs[(obs.tissue=='heart left ventricle')&obs.disease.isin(['dilated cardiomyopathy','normal'])]
rng=np.random.default_rng(1)
o=o.groupby(['donor_id','cell_type'],group_keys=False).apply(lambda g:g.sample(min(len(g),150),random_state=1))
print('cells',len(o),'donors',o.donor_id.nunique(),flush=True)
c=cellxgene_census.open_soma(uri=uri,context=ctx)
exp=c['census_data']['homo_sapiens']
var=exp.ms['RNA'].var.read(column_names=['soma_joinid','feature_id','feature_name']).concat().to_pandas()
ids=np.sort(o.soma_joinid.values)
rows=[];cols=[];vals=[]
for i in range(0,len(ids),5000):
    chunk=ids[i:i+5000]
    t=exp.ms['RNA'].X['raw'].read(coords=(chunk,)).tables().concat()
    rows.append(t['soma_dim_0'].to_numpy());cols.append(t['soma_dim_1'].to_numpy());vals.append(t['soma_data'].to_numpy())
    print(i,flush=True)
r=np.concatenate(rows);cc=np.concatenate(cols);v=np.concatenate(vals)
pos=pd.Series(np.arange(len(ids)),index=ids)
X=sp.csr_matrix((v,(pos[r].values,cc)),shape=(len(ids),int(var.soma_joinid.max())+1))
o=o.set_index('soma_joinid').loc[ids].reset_index()
o['grp']=o.donor_id+'|'+o.cell_type
G=pd.get_dummies(o.grp,sparse=False)
S=sp.csr_matrix(G.values.T.astype(np.float32))@X
keep=np.asarray(X.sum(0)).ravel()>0
df=pd.DataFrame(S[:,keep].toarray(),index=G.columns,columns=var.set_index('soma_joinid').loc[np.where(keep)[0],'feature_name'].values)
df.to_parquet('/tmp/claude-0/heart/reichart_LV_pseudobulk_sums.parquet')
meta=o.groupby('grp').agg(donor=('donor_id','first'),cell_type=('cell_type','first'),disease=('disease','first'),sex=('sex','first'),n=('soma_joinid','size'))
meta.to_csv('/tmp/claude-0/heart/reichart_LV_pseudobulk_meta.csv')
print(df.shape, meta.cell_type.value_counts())
