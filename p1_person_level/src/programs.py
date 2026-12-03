"""Gene programs (plan section 5.7).

Question: which known gene programs carry person-level variation, go with dementia beyond pathology, and
  make up the consensus response?
Method: Hallmark sets plus a heat-shock and an immediate-early set. Per subclass the set score of a sample
  is the mean region-standardized expression of the member genes; it is residualized within region on the
  covariates of the deviation (CPS_Global, age, sex, PMI, genes detected). Person share = ICC over CORE
  regions; donor value = mean over CORE regions and subclasses; partial Spearman with dementia given A and
  C; correlation with the consensus response R. Benjamini-Hochberg over the sets. Gene level: correlation
  of each gene's donor value with R computed without the gene's own subclass, averaged over subclasses,
  then a rank-sum enrichment test per set.
Inputs: aggregated counts, main response run (Dreal.npy, cells.csv, donor_response.csv), Hallmark GMT.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
import common as cm
from response import DEV_COV, deviation

GMT = os.environ.get("P1_GMT", "p1/h.all.v2026.2.Hs.symbols.gmt")
HSP = ["HSPA1A", "HSPA1B", "HSPB1", "DNAJB1", "HSPH1", "HSP90AA1", "HSPD1", "HSPE1", "BAG3", "DNAJA1", "HSPA8", "CRYAB", "HSPA4",
       "CHORDC1", "FKBP4", "STIP1", "HSP90AB1", "DNAJB6", "HSPA6", "HSPA4L"]
IEG = ["FOS", "FOSB", "JUN", "JUNB", "EGR1", "EGR3", "NR4A1", "NR4A2", "IER2", "ATF3", "DUSP1", "KLF4", "ARC", "NPAS4"]


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/programs"; os.makedirs(out, exist_ok=True)
    sets = {l.split("\t")[0].replace("HALLMARK_", ""): l.strip().split("\t")[2:] for l in open(GMT)}
    sets["HEAT_SHOCK_(custom)"] = HSP; sets["IMMEDIATE_EARLY_(custom)"] = IEG
    don = cm.load_donors(); subs = cm.primary_subclasses()
    Rall = pd.read_csv(f"{cm.OUT}/{tag}/donor_response.csv", index_col=0)["R"]
    Dreal = np.load(f"{cm.OUT}/{tag}/Dreal.npy"); cells = pd.read_csv(f"{cm.OUT}/{tag}/cells.csv"); donors = np.array(sorted(don.index))
    prog = {k: [] for k in sets}; iccs = {k: [] for k in sets}; gene_r = {}
    for c in subs:
        L, g, genes = cm.load_subclass(c)
        V0 = cm.region_resid(L, g, []); core = np.isin(g.region.values, cm.CORE) & ~np.isnan(V0[:, 0])
        gi = pd.Series(np.arange(len(genes)), index=genes)
        S = np.full((len(g), len(sets)), np.nan); used = []
        for j, (k, gs) in enumerate(sets.items()):
            idx = gi.reindex(gs).dropna().astype(int).values
            used.append(len(idx))
            if len(idx) >= 8: S[:, j] = V0[:, idx].mean(1)
        okc = ~np.isnan(S).all(0)
        D = np.full(S.shape, np.nan); D[:, okc] = deviation(np.where(np.isnan(S[:, okc]), 0, S[:, okc]), g, DEV_COV)
        D[np.isnan(V0[:, 0])] = np.nan
        gg = g[core]; cnt = gg.groupby("donor").size(); keep = gg.donor.isin(cnt[cnt >= 2].index).values
        ic = cm.icc_unbalanced(np.nan_to_num(D[core][keep]), pd.factorize(gg.donor.values[keep])[0])
        for j, k in enumerate(sets):
            if not okc[j]: continue
            iccs[k].append(ic[j])
            prog[k].append(pd.DataFrame({"donor": g.donor.values[core], "v": D[core, j]}).groupby("donor").v.mean().rename(c))
        # gene level: donor mean (CORE) of the gene's deviation against the response without this subclass
        Dg = deviation(V0, g, DEV_COV)
        dm = pd.DataFrame(Dg[core], index=g.donor.values[core]).groupby(level=0).mean()
        oth = np.where((cells.subclass != c) & cells.region.isin(cm.CORE))[0]
        Rm = pd.Series(np.nanmean(Dreal[:, oth], 1), index=donors).reindex(dm.index)
        rk = dm.rank().values; rr = Rm.rank().values
        rk = (rk - rk.mean(0)) / rk.std(0); rr = (rr - rr.mean()) / rr.std()
        gene_r[c] = pd.Series(rk.T @ rr / len(rr), index=genes)
        print(c, "sets used", int(okc.sum()), flush=True)
    rows = []
    cov = {"A": cm.COV_A, "C": cm.COV_C}
    for k in sets:
        if not prog[k]: continue
        P = pd.concat(prog[k], axis=1); v = P.mean(1)[P.notna().sum(1) >= 0.5 * P.shape[1]].rename("v")
        row = {"set": k, "n_subclasses": P.shape[1], "icc_core_median": float(np.median(iccs[k]))}
        d = pd.concat([v, Rall], axis=1).dropna(); row["spearman_with_R"] = float(d.v.corr(d.R, method="spearman"))
        for nm, cv in cov.items():
            d = pd.concat([v, don[["dementia"] + cv]], axis=1).dropna()
            r, p = cm.freedman_lane(d.v.values, d.dementia.values, d[cv].values, nperm=5000)
            row[f"dementia_r_{nm}"] = r; row[f"dementia_p_{nm}"] = p
        rows.append(row)
    T = pd.DataFrame(rows)
    for nm in cov: T[f"dementia_q_{nm}"] = bh(T[f"dementia_p_{nm}"].values)
    G = pd.concat(gene_r, axis=1); gm = G.mean(1)[G.notna().sum(1) >= 10].sort_values(ascending=False)
    G.assign(mean_r=G.mean(1), n_subclasses=G.notna().sum(1)).sort_values("mean_r", ascending=False).to_csv(f"{out}/gene_correlation_with_response.csv.gz")
    enr = []
    for k, gs in sets.items():
        inn = gm.index.isin(gs)
        if inn.sum() < 8: continue
        u = stats.mannwhitneyu(gm[inn], gm[~inn], alternative="two-sided")
        enr.append({"set": k, "n_genes": int(inn.sum()), "mean_r_in": float(gm[inn].mean()), "mean_r_out": float(gm[~inn].mean()), "auc": float(u.statistic / (inn.sum() * (~inn).sum())), "p_enrich": float(u.pvalue)})
    E = pd.DataFrame(enr); E["q_enrich"] = bh(E.p_enrich.values)
    T = T.merge(E, on="set", how="left").sort_values("dementia_p_A")
    T.to_csv(f"{out}/programs.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 100)
    print(T.round(3).to_string())
    print("top genes with the response:", list(gm.index[:40])); print("bottom genes:", list(gm.index[-40:]))
