"""Follow-ups 3-4: a second, LDSC-independent cell-type test at the gene level (MAGMA-like competitive test).
For each atlas gene (universe = 16,224 genes, +/-100 kb, GRCh37), gene statistic = mean SNP chi^2 over HapMap3 SNPs
in the window. Regress it on set membership with covariates for what inflates chi^2 regardless of biology:
log(number of SNPs), mean LD score and its square, log(gene length). SE by block jackknife over 200 contiguous
gene blocks (handles correlation between neighbouring genes). Random gene sets (20, same size) give an
empirical null for each trait. Works for any ancestry given a matching LD score file (EUR or AFR).
Usage: python -I gene_level_test.py <sumstats.gz> <ldscore.gz> <genes_hg19.tsv> <out.tsv> <genesets.tsv> [<genesets2.tsv> ...]
"""
import sys
import numpy as np, pandas as pd

ss_f, ld_f, genes_f, out = sys.argv[1:5]
gs = pd.concat([pd.read_csv(f, sep="\t") for f in sys.argv[5:]])
gs = gs[~gs.set.str.contains("__") & (gs.set != "all_genes")].drop_duplicates(["set", "SYMBOL"])
universe = set(pd.read_csv(sys.argv[5], sep="\t").query("set == 'all_genes'").SYMBOL)
ss = pd.read_csv(ss_f, sep="\t", usecols=["SNP", "Z"]).dropna()
ld = pd.read_csv(ld_f, sep="\t", usecols=["CHR", "SNP", "BP", "L2"])
m = ld.merge(ss, on="SNP"); m["chi2"] = m.Z ** 2
m = m[m.chi2 < max(80, 0.001 * m.chi2.max())]            # drop extreme SNPs (as LDSC does) so one locus cannot dominate
genes = pd.read_csv(genes_f, sep="\t").drop_duplicates("SYMBOL")
genes = genes[genes.SYMBOL.isin(universe) & genes.CHR.astype(str).isin([str(c) for c in range(1, 23)])].copy()
genes["CHR"] = genes.CHR.astype(int)
rows = []
for c, g in genes.groupby("CHR"):
    s = m[m.CHR == c].sort_values("BP")
    bp = s.BP.values; cx = np.r_[0, np.cumsum(s.chi2.values)]; cl = np.r_[0, np.cumsum(s.L2.values)]
    lo = np.searchsorted(bp, g.START.values - 100_000); hi = np.searchsorted(bp, g.END.values + 100_000, side="right")
    n = hi - lo
    rows.append(pd.DataFrame({"SYMBOL": g.SYMBOL.values, "CHR": c, "START": g.START.values, "n": n,
                              "chi2": (cx[hi] - cx[lo]) / np.maximum(n, 1), "ldm": (cl[hi] - cl[lo]) / np.maximum(n, 1),
                              "glen": g.END.values - g.START.values + 1}))
G = pd.concat(rows); G = G[G.n >= 5].sort_values(["CHR", "START"]).reset_index(drop=True)
G["block"] = np.arange(len(G)) * 200 // len(G)
cov = np.column_stack([np.ones(len(G)), np.log(G.n), G.ldm, G.ldm ** 2, np.log(G.glen)])
y = G.chi2.values


def fit(x):
    X = np.column_stack([x, cov]); b = np.linalg.lstsq(X, y, rcond=None)[0][0]
    jk = []
    for k in range(200):
        keep = G.block.values != k
        jk.append(np.linalg.lstsq(X[keep], y[keep], rcond=None)[0][0])
    jk = np.array(jk); se = np.sqrt(199 / 200 * ((jk - jk.mean()) ** 2).sum())
    return b, se


res = []
for s, d in gs.groupby("set"):
    x = G.SYMBOL.isin(set(d.SYMBOL)).astype(float).values
    b, se = fit(x); res.append(dict(set=s, n_genes=int(x.sum()), beta=b, se=se, z=b / se))
R = pd.DataFrame(res)
rnd = R[R.set.str.startswith("random")].z.values
R["emp_p"] = [(1 + (rnd >= z).sum()) / (1 + len(rnd)) for z in R.z]
R["trait"] = ss_f.split("/")[-1].replace(".sumstats.gz", ""); R["genes_tested"] = len(G); R["mean_chi2"] = y.mean()
R.to_csv(out, sep="\t", index=False)
print(R.trait[0], "genes", len(G), "mean gene chi2 %.3f" % y.mean(), "random z sd %.2f" % rnd.std())
print(R[R.set.isin(["Fibro_pooled", "Ligament_Fibro", "Disc_Fibro", "Chondro_pooled", "Structural_pooled", "Brain_Neuron_pooled", "Neuron_all", "DRG_Neuron"])][["set", "z", "emp_p"]].round(3).to_string(index=False))
