"""Person-share map (plan sections 4.1, 5.1).

Question: how much of the variation of a gene within a cell type is shared by the regions of one person,
  how much of that is removed by pathology, demographics, tissue quality, technical covariates and supertype
  composition, and how does it compare with the agreement of two library chemistries of the same region?
Method: log2(CPM+1) residualized on nested covariate models within region and standardized; unbalanced
  one-way ICC(1) per gene over regions; null = donor labels permuted within region; ceiling = ICC between
  the main and the second chemistry of one region against the ICC between two regions for the same donors.
  Person-level axes = principal components of donor-mean residual profiles in MTG and MEC, tested in DFC.
Inputs: aggregated counts (P1_AGG), CPS file, quantitative neuropathology (see common.py).
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm

MODELS = {"M0": [], "M1": ["cps_ab", "cps_tau"], "M2": ["cps_ab", "cps_tau", "age", "female", "apoe4"],
          "M3": ["cps_ab", "cps_tau", "age", "female", "apoe4", "PMI", "ph", "RIN"],
          "M4": ["cps_ab", "cps_tau", "age", "female", "apoe4", "PMI", "ph", "RIN", "lognuc", "depth", "ngenes"],
          "M5": ["cps_ab", "cps_tau", "age", "female", "apoe4", "PMI", "ph", "RIN", "lognuc", "depth", "ngenes", "st1", "st2"]}
SETS = {"CORE": (cm.CORE, 2), "ALL": (cm.REGIONS, 6)}
CONTROLS = ["GSTM1", "ERAP2", "HLA-DRB5", "HLA-DQA1", "CHI3L2", "PEX6", "ZNF37BP", "THNSL2", "PSPHP1", "GSTT2B"]
ASSOC = ["ph", "RIN", "PMI", "age", "female", "apoe4", "dementia", "cps_global", "late", "lewy", "severe", "braak"]


def summarize(icc, null):
    return {"median": float(np.median(icc)), "q25": float(np.quantile(icc, .25)), "q75": float(np.quantile(icc, .75)),
            "frac_gt_0.5": float((icc > 0.5).mean()), "null_median": float(np.mean([np.median(n) for n in null])),
            "null_q95": float(np.mean([np.quantile(n, .95) for n in null])),
            "frac_above_null95": float((icc > np.mean([np.quantile(n, .95) for n in null])).mean())}


def run(c, out, nperm=20, seed=cm.SEED):
    rng = np.random.default_rng(seed)
    L, g, genes = cm.load_subclass(c)
    P = cm.supertype_pcs(c, g); g["st1"] = P[:, 0]; g["st2"] = P[:, 1]
    res = {"subclass": c, "class": cm.CLASS.get(c), "n_genes": int(len(genes)), "n_samples": int(len(g)),
           "regions": g.region.value_counts().to_dict(), "icc": {}}
    R = {m: cm.region_resid(L, g, cov) for m, cov in MODELS.items()}
    keepcsv = {}
    for sname, (regs, mind) in SETS.items():
        base = g.region.isin(regs).values & ~np.isnan(R["M5"][:, 0])
        gg = g[base]; cnt = gg.groupby("donor").size()
        sel = base & g.donor.isin(cnt[cnt >= mind].index).values
        if sel.sum() < 40: continue
        gg = g[sel]; dc = pd.factorize(gg.donor)[0]
        e = {"n_donors": int(dc.max() + 1), "n_samples": int(len(gg)), "regions_used": sorted(gg.region.unique().tolist())}
        for m in MODELS:
            V = R[m][sel]; icc = cm.icc_unbalanced(V, dc)
            null = []
            for _ in range(nperm):
                pc = dc.copy()
                for r in gg.region.unique():
                    ii = np.where(gg.region.values == r)[0]; pc[ii] = rng.permutation(pc[ii])
                null.append(cm.icc_unbalanced(V, pc))
            e[m] = summarize(icc, null)
            keepcsv[f"{sname}_{m}"] = icc
        res["icc"][sname] = e
    df = pd.DataFrame(keepcsv, index=genes); df["mean_log2cpm"] = L.mean(0)
    df.to_csv(f"{out}/icc_{c}.csv.gz")
    if "CORE_M4" in df:
        res["top_genes_CORE_M4"] = [(k, round(float(v), 2)) for k, v in df["CORE_M4"].sort_values(ascending=False).head(40).items()]
        res["controls_CORE_M0_M4"] = {k: [round(float(df.at[k, "CORE_M0"]), 2), round(float(df.at[k, "CORE_M4"]), 2)] for k in CONTROLS if k in df.index}
    # ---- ceiling: two chemistries of the same region against two regions, same donors, region-standardized only
    try:
        Lr, gr, _ = cm.load_subclass(c, kind="rep", genes_keep=genes)
        gord = pd.Series(np.arange(len(genes)), index=genes)
        Vm = R["M0"]; Vr = cm.region_resid(Lr, gr, [], min_extra=15)
        res["ceiling"] = {}
        for r in gr.region.unique():
            a = pd.Series(np.where((g.region == r).values)[0], index=g.donor[g.region == r].values)
            b = pd.Series(np.where((gr.region == r).values & ~np.isnan(Vr[:, 0]))[0], index=gr.donor[(gr.region == r).values & ~np.isnan(Vr[:, 0])].values)
            common = a.index.intersection(b.index)
            if len(common) < 15: continue
            X = np.vstack([Vm[a[common].values], Vr[b[common].values]])
            X = np.vstack([cm.zs(X[:len(common)]), cm.zs(X[len(common):])])
            dc = np.tile(np.arange(len(common)), 2)
            icc_rep = cm.icc_unbalanced(X, dc)
            e = {"n_donors": int(len(common)), "same_region_two_chemistries_median": float(np.nanmedian(icc_rep))}
            for r2 in cm.CORE:
                if r2 == r: continue
                a2 = pd.Series(np.where((g.region == r2).values)[0], index=g.donor[g.region == r2].values)
                cm2 = common.intersection(a2.index)
                if len(cm2) < 15: continue
                X2 = np.vstack([cm.zs(Vm[a[cm2].values]), cm.zs(Vm[a2[cm2].values])])
                e[f"two_regions_{r}_{r2}_median"] = float(np.nanmedian(cm.icc_unbalanced(X2, np.tile(np.arange(len(cm2)), 2))))
                X3 = np.vstack([cm.zs(Vr[b[cm2].values]), cm.zs(Vm[a2[cm2].values])])
                e[f"two_regions_two_chemistries_{r}rep_{r2}_median"] = float(np.nanmedian(cm.icc_unbalanced(X3, np.tile(np.arange(len(cm2)), 2))))
            res["ceiling"][r] = e
    except FileNotFoundError:
        pass
    # ---- person-level axes: train on MTG + MEC donor means, test in DFC
    res["axes"] = {}
    don = cm.load_donors()
    for m in ("M1", "M4"):
        V = R[m]
        def mat(region):
            ii = np.where((g.region == region).values & ~np.isnan(V[:, 0]))[0]
            return pd.DataFrame(V[ii], index=g.donor.values[ii])
        A, B, T = mat("MTG"), mat("MEC"), mat("DFC")
        common = A.index.intersection(B.index).intersection(T.index)
        if len(common) < 30:
            common = A.index.intersection(T.index)
            if len(common) < 30: continue
            tr = A.loc[common].values; trn = "MTG"
        else:
            tr = (A.loc[common].values + B.loc[common].values) / 2; trn = "MTG+MEC"
        te = T.loc[common].values; tr = tr - tr.mean(0); te = te - te.mean(0)
        U, S, Vt = np.linalg.svd(tr, full_matrices=False)
        pcs = []; d2 = don.reindex(common); sc_all = {}
        for k in range(5):
            s_tr = U[:, k] * S[k]; s_te = te @ Vt[k]
            r = float(np.corrcoef(s_tr, s_te)[0, 1])
            nul = [abs(np.corrcoef(s_tr, rng.permutation(s_te))[0, 1]) for _ in range(500)]
            sc = (s_tr / s_tr.std() + s_te / s_te.std()) / 2; sc_all[f"PC{k + 1}"] = sc
            assoc = {a: round(float(pd.Series(sc, index=common).corr(d2[a], method="spearman")), 2) for a in ASSOC}
            order = np.argsort(Vt[k])
            pcs.append({"pc": k + 1, "var_share_train": round(float(S[k] ** 2 / (S ** 2).sum()), 3), "r_train_test": round(r, 2),
                        "null_abs_q95": round(float(np.quantile(nul, .95)), 2), "assoc_spearman": assoc,
                        "top_pos": [str(x) for x in genes[order[-30:]][::-1]], "top_neg": [str(x) for x in genes[order[:30]]]})
        res["axes"][m] = {"train": trn, "n_donors": int(len(common)), "pcs": pcs}
        if m == "M4":
            pd.DataFrame(sc_all, index=common).to_csv(f"{out}/axes_{c}.csv")
            pd.DataFrame(Vt[:5].T, index=genes, columns=[f"PC{k + 1}" for k in range(5)]).to_csv(f"{out}/axes_loadings_{c}.csv.gz")
    json.dump(res, open(f"{out}/share_{c}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    out = f"{cm.OUT}/person_share"; os.makedirs(out, exist_ok=True)
    subs = sys.argv[1:] or cm.primary_subclasses()
    for c in subs:
        if os.path.exists(f"{out}/share_{c}.json") and not sys.argv[1:]: continue
        r = run(c, out)
        s = " | ".join(f"{m} {r['icc']['CORE'][m]['median']:.2f}" for m in MODELS) if "CORE" in r["icc"] else "no CORE"
        a = r["icc"].get("ALL", {})
        print(f"{c}: genes {r['n_genes']}; CORE n={r['icc'].get('CORE', {}).get('n_donors')} {s}; ALL n={a.get('n_donors')} M4 {a.get('M4', {}).get('median', float('nan')):.2f}; "
              f"null95 {r['icc']['CORE']['M4']['null_q95']:.2f}; ceiling {json.dumps({k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in r.get('ceiling', {}).items()})}", flush=True)
