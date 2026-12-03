"""Local or person-wide response (plan section 5.4).

Question: within one person, do regions with more local pathology than expected show a more disease-like
  expression score, or does the score vary between persons as a whole?
Method: sample scores residualized on technical covariates and standardized within region and subclass are
  averaged over subclasses to one value per donor and region (C). Local pathology L is the within-region
  z-score of log10 AT8 area (primary), of log10 6E10 area or of CPS_Local. For donors with at least three regions the
  between-person slope (donor means of C on donor means of L) and the within-person slope (donor-centred C
  on donor-centred L) are estimated; the within-person slope is tested by exchanging whole within-person
  pathology profiles among donors with the same regions. Slopes are corrected for unreliability of L under
  classical independent errors, and the score variance is split into four parts.
Inputs: sample_scores.csv of the main response run, local pathology table (common.load_local).
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm

REG9 = [r for r in cm.REGIONS if r != "LEC"]


def tables(long, loc, measure, subclasses=None, value="S_T"):
    d = long[long.region.isin(REG9)]
    if subclasses is not None: d = d[d.subclass.isin(subclasses)]
    nsub = d.groupby("region").subclass.nunique()
    c = d.dropna(subset=[value]).groupby(["donor", "region"])[value].agg(["mean", "size"]).reset_index()
    c = c[c["size"] >= 0.5 * c.region.map(nsub)]
    C = c.pivot(index="donor", columns="region", values="mean")
    L = loc[loc.lec_from_mec == 0].pivot(index="donor", columns="region", values=measure).reindex(index=C.index, columns=C.columns)
    C = C.where(L.notna()); L = L.where(C.notna())
    keep = C.notna().sum(1) >= 3
    return C[keep], L[keep]


def slopes(C, L):
    """Between-person slope (donor means, weighted by the number of regions) and within-person slope."""
    m = C.notna().values; k = m.sum(1); N = m.sum(); D = len(C)
    Cb = C.mean(1).values; Lb = L.mean(1).values
    gC = (k * Cb).sum() / N; gL = (k * Lb).sum() / N
    xb = Lb - gL; yb = Cb - gC
    bB = float((k * xb * yb).sum() / (k * xb * xb).sum())
    c = C.values - Cb[:, None]; l = L.values - Lb[:, None]
    bW = float((c[m] * l[m]).sum() / (l[m] ** 2).sum())
    tot = float(((C.values[m] - gC) ** 2).sum() / N)
    vLb = float((k * xb ** 2).sum() / N); vLw = float((l[m] ** 2).sum() / N)
    between = float((k * yb ** 2).sum() / N); within = float((c[m] ** 2).sum() / N)
    parts = {"between_explained_by_person_mean_pathology": bB ** 2 * vLb / tot, "between_remainder": (between - bB ** 2 * vLb) / tot,
             "within_explained_by_local_pathology": bW ** 2 * vLw / tot, "within_remainder": (within - bW ** 2 * vLw) / tot}
    aux = {"var_Lbar": vLb, "var_within_L": vLw, "mean_inv_k": float(D / N), "var_L_total": float(((L.values[m] - gL) ** 2).sum() / N),
           "r_between": float((k * xb * yb).sum() / np.sqrt((k * xb ** 2).sum() * (k * yb ** 2).sum())),
           "r_within": float(np.corrcoef(c[m], l[m])[0, 1])}
    return bB, bW, parts, aux


def corrected(bB, bW, aux, lam):
    """Classical independent error of variance (1 - lam) in each region's L (unit variance within region)."""
    se2 = 1 - lam
    relB = 1 - se2 * aux["mean_inv_k"] / aux["var_Lbar"]
    relW = 1 - se2 * (1 - aux["mean_inv_k"]) / aux["var_within_L"]
    return {"reliability_between": relB, "reliability_within": relW, "between_slope": bB / relB if relB > 0 else None,
            "within_slope": bW / relW if relW > 0.05 else None}


def analyse(C, L, nperm=5000, nboot=2000, seed=cm.SEED):
    rng = np.random.default_rng(seed)
    bB, bW, parts, aux = slopes(C, L)
    sig = C.notna().apply(lambda r: "".join("1" if v else "0" for v in r), axis=1)
    groups = [np.where(sig.values == s)[0] for s in sig.unique()]
    Cb = C.mean(1); cv = C.sub(Cb, axis=0).values; lv = L.sub(L.mean(1), axis=0).values; m = ~np.isnan(cv)
    den = (lv[m] ** 2).sum(); cnt = 0; fixed = sum(len(g) for g in groups if len(g) < 2)
    for _ in range(nperm):
        pi = np.arange(len(C))
        for g in groups:
            if len(g) > 1: pi[g] = rng.permutation(g)
        lp = lv[pi]
        cnt += abs((cv[m] * lp[m]).sum() / den) >= abs(bW) - 1e-12
    p = (cnt + 1) / (nperm + 1)
    bs = []
    for _ in range(nboot):
        ix = rng.integers(0, len(C), len(C))
        b1, b2, _, _ = slopes(C.iloc[ix], L.iloc[ix]); bs.append((b1, b2, b2 - b1))
    bs = np.array(bs)
    out = {"n_donors": int(len(C)), "n_cells": int(m.sum()), "regions_per_donor": {int(k): int(v) for k, v in pd.Series(m.sum(1)).value_counts().sort_index().items()},
           "between_slope": bB, "between_ci95": [float(np.quantile(bs[:, 0], .025)), float(np.quantile(bs[:, 0], .975))],
           "within_slope": bW, "within_ci95": [float(np.quantile(bs[:, 1], .025)), float(np.quantile(bs[:, 1], .975))],
           "within_minus_between_ci95": [float(np.quantile(bs[:, 2], .025)), float(np.quantile(bs[:, 2], .975))],
           "p_within_permutation": float(p), "donors_not_permuted": int(fixed), "variance_shares": parts, "aux": aux,
           "corrected": {str(lam): corrected(bB, bW, aux, lam) for lam in (0.95, 0.9, 0.8, 0.7)}}
    return out


def specificity(C, L):
    """Correlation of the score in region r with pathology of the same region against pathology of other regions."""
    regs = list(C.columns); M = pd.DataFrame(index=regs, columns=regs, dtype=float)
    for a in regs:
        for b in regs:
            d = pd.concat([C[a], L[b]], axis=1).dropna()
            M.at[a, b] = d.iloc[:, 0].corr(d.iloc[:, 1], method="spearman") if len(d) >= 25 else np.nan
    diag = np.array([M.at[r, r] for r in regs]); off = M.values[~np.eye(len(regs), dtype=bool)]
    return M, {"same_region_mean": float(np.nanmean(diag)), "other_region_mean": float(np.nanmean(off))}


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/local_vs_person"; os.makedirs(out, exist_ok=True)
    long = pd.read_csv(f"{cm.OUT}/{tag}/sample_scores.csv"); loc = cm.load_local()
    loc["cps_local_z"] = loc.groupby("region").cps_local.transform(lambda v: (v - v.mean()) / v.std(ddof=1))   # same scale as the other measures
    don = cm.load_donors()
    res = {}
    classes = {"consensus": None}
    for cl in ["excitatory", "inhibitory", "astrocyte", "microglia-PVM", "oligodendrocyte", "OPC"]:
        classes[cl] = [c for c in long.subclass.unique() if cm.CLASS.get(c) == cl]
    for meas in ("at8", "a6e10", "cps_local_z"):
        for cl, subs in classes.items():
            if meas != "at8" and cl != "consensus": continue
            C, L = tables(long, loc, meas, subs)
            r = analyse(C, L, nperm=5000 if cl == "consensus" else 2000, nboot=2000 if cl == "consensus" else 500)
            if cl == "consensus":
                M, sp = specificity(C, L); r["specificity"] = sp; M.to_csv(f"{out}/score_by_pathology_region_{meas}.csv")
                wide = C.notna().sum(1) >= 6
                r["wide_donors_only"] = analyse(C[wide], L[wide], nperm=2000, nboot=500)
                g = don["cps_global"].reindex(C.index)
                r["score_vs_global_cps_by_region"] = {reg: float(C[reg].corr(g, method="spearman")) for reg in C.columns if C[reg].notna().sum() >= 25}
            res[f"{meas}|{cl}"] = r
            print(f"{meas:9s} {cl:16s} n={r['n_donors']:3d} between {r['between_slope']:+.3f} [{r['between_ci95'][0]:+.2f},{r['between_ci95'][1]:+.2f}]  "
                  f"within {r['within_slope']:+.3f} [{r['within_ci95'][0]:+.2f},{r['within_ci95'][1]:+.2f}] p={r['p_within_permutation']:.4f}  "
                  f"shares {json.dumps({k: round(v, 3) for k, v in r['variance_shares'].items()})}", flush=True)
    json.dump(res, open(f"{out}/local_vs_person.json", "w"), indent=1)
