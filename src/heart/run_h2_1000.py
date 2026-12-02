import sys, json, pandas as pd; sys.path.insert(0,'/tmp/claude-0/heart/src'); import geneset_cc as G
_load=G.load
def load_sub(cohort):
    c,sub=cohort.split(':')
    X,S=_load(c)
    if c=='MAGNet':
        meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE141910_meta.csv',index_col=0)
        ids={'HF':X.columns,'DCM':meta.index[meta.etiology.str.startswith('Dilated')]}[sub]
    else:
        meta=pd.read_csv('/mnt/project-files/heart-data/processed/GSE57338_meta.csv',index_col=0)
        ids={'HF':X.columns,'ICM':meta.index[meta['disease status']=='ischemic'],'IDCM':meta.index[meta['disease status']=='idiopathic dilated CMP']}[sub]
    ids=[i for i in X.columns if i in set(ids)]
    return X[ids],S.loc[ids]
G.load=load_sub
P=[
('P1 Zheng2023 m6A (ICM; 원 코호트 GSE5406 대신)','GSE57338:ICM',['WTAP','ZC3H13','YTHDC1','FMR1','FTO','RBM15','YTHDF3'],'30/88'),
('P2 Chen2024 cuproptosis (ICM)','GSE57338:ICM',['FDX1','LIPT1','LIAS','DLD','DLAT','PDHA1','PDHB','MTF1','GLS','CDKN2A'],'50/45'),
('P3 Liu2025 m5C (HF)','MAGNet:HF',['NSUN6','DNMT3A','DNMT3B','ALYREF','NOP2','NSUN3','NSUN7','DNMT1','TRDMT1'],'68/132'),
('P4 Zhao2025 disulfidptosis (HF)','MAGNet:HF',['SLC7A11','SLC3A2','RPN1','NCKAP1'],'131/69'),
('P5 Zhang2026 mechanical stimulus (HF)','MAGNet:HF',['PTN','PPL','STRBP','MDK','SLC2A1','CASP1','SERPINE2','NPPA','GADD45A','PDE2A','THBS1'],'165/35'),
('P6a Bo2025 disulfidptosis (DCM, MAGNet)','MAGNet:DCM',['GYS1','NDUFS1','NDUFA11','NUBPL','ACTN4','MYH10','PDLIM1','SLC7A11','NCKAP1','SLC3A2','RPN1','ACTB','CD2AP','CAPZB','DSTN','IQGAP1','MYL6','TLN1','OXSM'],'177/66 (통합)'),
('P6b Bo2025 disulfidptosis (IDCM, GSE57338)','GSE57338:IDCM',['GYS1','NDUFS1','NDUFA11','NUBPL','ACTN4','MYH10','PDLIM1','SLC7A11','NCKAP1','SLC3A2','RPN1','ACTB','CD2AP','CAPZB','DSTN','IQGAP1','MYL6','TLN1','OXSM'],'177/66 (통합)'),
('P7 Guo2024 ferroptosis (ICM)','GSE57338:ICM',['ARRDC3','IL33','ENPP2','RGS4','PLIN2','TXNRD1','ARNTL','LPCAT3','STAT3','STEAP3','SLC2A1','NQO1','NNMT','CYBB','ALOX5'],'미보고'),
('P8 Yang2024 RNA modification writers (HF)','MAGNet:HF',['METTL3','METTL14','WTAP','RBM15','RBM15B','ZC3H13','VIRMA','KIAA1429','TRMT61A','TRMT10C','TRMT61B','TRMT6','CPSF1','CPSF2','CPSF3','CPSF4','CSTF1','CSTF2','CSTF3','CFI','PCF11','CLP1','NUDT21','PABPN1','ADAR','ADARB1','ADARB2','METTL1','WDR4'],'미보고'),
]
res=[]
for name,coh,genes,paper in P:
    o=G.run(name,genes,coh,ndraw=300,reps=1000,nullreps=50,algo=('pam' if name.startswith('P7') else 'km')); o['paper_sizes']=paper; res.append(o); print(json.dumps(o,ensure_ascii=False,default=float),flush=True)
pd.DataFrame(res).to_csv('/tmp/claude-0/heart/h2_results_1000.csv',index=False)
