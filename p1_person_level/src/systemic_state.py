"""Systemic-state markers (exploratory; added after the first results, see CHANGELOG.md of 2026-12-03).

Question: is the consensus response the same person-level axis as a few genes whose expression is known to
  follow body temperature, osmolality, glucocorticoids or the time of day, and does the dementia association
  of the response remain when such a marker is held fixed?
Method: per subclass the deviation of each marker gene (within-region residual on the covariates of the
  response deviation, standardized); marker value = mean over the member genes that pass the expression
  filter; donor value = mean over CORE regions, then over subclasses. Reported: person share (ICC over CORE
  regions), correlation with the response computed without the marker's own subclass, partial Spearman with
  dementia given A, B, C, the response given the same sets plus the marker, and the marker given A plus the
  response. A second version without any donor covariate is correlated with tissue and donor variables.
Inputs: aggregated counts, main response run (Dreal.npy, cells.csv, donor_response.csv), Hallmark GMT.
Note: the marker sets were written down after CIRBP and heat-shock genes were seen among the genes most
  associated with the response, and before any of their associations with dementia was computed.
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm
from response import DEV_COV, deviation
from programs import HSP, GMT

SETS = {"CIRBP": ["CIRBP"], "RBM3": ["RBM3"], "heat_shock": HSP,
        "osmotic": ["SLC5A3", "SLC6A6", "SLC6A12", "AKR1B1", "NFAT5", "SLC38A2"],
        "glucocorticoid": ["FKBP5", "TSC22D3", "ZBTB16", "PER1", "KLF9", "SGK1", "DDIT4", "KLF15", "PDK4", "ERRFI1", "CDKN1A", "MT1X", "MT2A",
                           "NFKBIA", "DUSP1", "IRS2", "CEBPD", "SULT1A1"],
        "clock_day": ["PER1", "PER2", "PER3", "NR1D1", "NR1D2", "DBP", "TEF", "HLF", "CIART", "BHLHE40", "BHLHE41"],
        "clock_night": ["ARNTL", "NPAS2", "CLOCK", "NFIL3", "CRY1", "RORA"]}
MIN_GENES = {"CIRBP": 1, "RBM3": 1}
DONORVARS = ["ph", "RIN", "PMI", "age", "female", "brain_wt", "severe", "dementia", "cps_global", "braak", "q_neun", "mmse"]


def fl(x, y, Z, nperm=5000):
    r, p = cm.freedman_lane(x, y, Z, nperm=nperm)
    return {"r": r, "p": p, "n": int(len(x))}


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/systemic_state"; os.makedirs(out, exist_ok=True)
    hall = {l.split("\t")[0].replace("HALLMARK_", ""): l.strip().split("\t")[2:] for l in open(GMT)}
    sets = dict(SETS); sets["oxidative_phosphorylation"] = hall["OXIDATIVE_PHOSPHORYLATION"]; sets["hypoxia"] = hall["HYPOXIA"]
    don = cm.load_donors(); subs = cm.primary_subclasses(); donors = np.array(sorted(don.index))
    R = pd.read_csv(f"{cm.OUT}/{tag}/donor_response.csv", index_col=0)["R"]
    Dreal = np.load(f"{cm.OUT}/{tag}/Dreal.npy"); cells = pd.read_csv(f"{cm.OUT}/{tag}/cells.csv")
    adj = {k: [] for k in sets}; raw = {k: [] for k in sets}; icc = {k: [] for k in sets}; loo = {k: [] for k in sets}; used = {k: {} for k in sets}
    for c in subs:
        L, g, genes = cm.load_subclass(c)
        V0 = cm.region_resid(L, g, []); ok = ~np.isnan(V0[:, 0]); core = np.isin(g.region.values, cm.CORE) & ok
        gi = pd.Series(np.arange(len(genes)), index=genes)
        oth = np.where((cells.subclass != c) & cells.region.isin(cm.CORE))[0]
        Rm = pd.Series(np.nanmean(Dreal[:, oth], 1), index=donors)
        gg = g[core]; cnt = gg.groupby("donor").size(); keep = gg.donor.isin(cnt[cnt >= 2].index).values
        for k, gs in sets.items():
            idx = gi.reindex(gs).dropna().astype(int).values
            if len(idx) < MIN_GENES.get(k, 3): continue
            used[k][c] = [str(x) for x in genes[idx]]
            D = deviation(V0[:, idx], g, DEV_COV)
            v = np.nanmean(D, 1); v0 = V0[:, idx].mean(1)
            okv = core & ~np.isnan(v)
            adj[k].append(pd.Series(v[okv], index=g.donor.values[okv]).groupby(level=0).mean().rename(c))
            raw[k].append(pd.Series(v0[core], index=g.donor.values[core]).groupby(level=0).mean().rename(c))
            vv = v[core][keep]; dd = gg.donor.values[keep]; m = ~np.isnan(vv)
            icc[k].append(float(cm.icc_unbalanced(vv[m][:, None], pd.factorize(dd[m])[0])[0]))
            d = pd.concat([adj[k][-1], Rm.rename("R")], axis=1).dropna()
            loo[k].append(float(d.iloc[:, 0].corr(d.R, method="spearman")))
    res = {}; cons = {}; cons_raw = {}
    for k in sets:
        if not adj[k]: continue
        P = pd.concat(adj[k], axis=1); v = P.mean(1)[P.notna().sum(1) >= 0.5 * P.shape[1]].rename(k); cons[k] = v
        Q = pd.concat(raw[k], axis=1); cons_raw[k] = Q.mean(1)[Q.notna().sum(1) >= 0.5 * Q.shape[1]].rename(k)
        e = {"n_subclasses": int(P.shape[1]), "genes_used_median": float(np.median([len(x) for x in used[k].values()])),
             "genes_used_union": sorted(set(sum(used[k].values(), []))), "icc_core_median": float(np.median(icc[k])),
             "spearman_with_response_other_subclasses_mean": float(np.mean(loo[k])),
             "spearman_with_response_other_subclasses_range": [float(np.min(loo[k])), float(np.max(loo[k]))]}
        d = pd.concat([v, R], axis=1).dropna(); e["spearman_consensus_with_R"] = float(d[k].corr(d.R, method="spearman")); e["n"] = int(len(d))
        for nm, cv in cm.COVSETS.items():
            d = pd.concat([v, R, don[["dementia"] + cv]], axis=1).dropna()
            e[f"marker_dementia_{nm}"] = fl(d[k].values, d.dementia.values, d[cv].values)
            e[f"response_dementia_{nm}"] = fl(d.R.values, d.dementia.values, d[cv].values)
            e[f"response_dementia_{nm}_plus_marker"] = fl(d.R.values, d.dementia.values, d[cv + [k]].values)
            e[f"marker_dementia_{nm}_plus_response"] = fl(d[k].values, d.dementia.values, d[cv + ["R"]].values)
        d = pd.concat([cons_raw[k], don[DONORVARS]], axis=1)
        e["unadjusted_marker_spearman_with"] = {x: float(d[k].corr(d[x], method="spearman")) for x in DONORVARS}
        res[k] = e
    C = pd.DataFrame(cons); C.join(R).to_csv(f"{out}/systemic_state_donor.csv")
    # markers together
    main = [k for k in ("CIRBP", "heat_shock", "osmotic", "glucocorticoid") if k in C]
    d = pd.concat([C[main], R, don[["dementia"] + cm.COV_C]], axis=1).dropna()
    X = np.column_stack([np.ones(len(d)), d[main].values]); b = np.linalg.lstsq(X, d.R.values, rcond=None)[0]
    res["_together"] = {"markers": main, "n": int(len(d)), "r2_of_response_on_markers": float(1 - ((d.R.values - X @ b) ** 2).sum() / ((d.R.values - d.R.mean()) ** 2).sum()),
                        "marker_correlations": C[main].corr(method="spearman").round(3).to_dict()}
    for nm, cv in cm.COVSETS.items():
        res["_together"][f"response_dementia_{nm}_plus_markers"] = fl(d.R.values, d.dementia.values, d[cv + main].values)
        res["_together"][f"response_dementia_{nm}"] = fl(d.R.values, d.dementia.values, d[cv].values)
    json.dump(res, open(f"{out}/systemic_state.json", "w"), indent=1)
    for k, e in res.items():
        if k.startswith("_"): continue
        print(f"{k:26s} sub {e['n_subclasses']:2d} genes {e['genes_used_median']:.0f} icc {e['icc_core_median']:.2f}  r(resp, other subclasses) {e['spearman_with_response_other_subclasses_mean']:+.2f} "
              f"[{e['spearman_with_response_other_subclasses_range'][0]:+.2f},{e['spearman_with_response_other_subclasses_range'][1]:+.2f}]  cons~R {e['spearman_consensus_with_R']:+.2f} | "
              f"marker~dem A {e['marker_dementia_A']['r']:+.2f} (p {e['marker_dementia_A']['p']:.3f}) B {e['marker_dementia_B']['r']:+.2f} C {e['marker_dementia_C']['r']:+.2f} | "
              f"R~dem A {e['response_dementia_A']['r']:+.2f} -> +marker {e['response_dementia_A_plus_marker']['r']:+.2f} (p {e['response_dementia_A_plus_marker']['p']:.3f}); "
              f"C {e['response_dementia_C']['r']:+.2f} -> {e['response_dementia_C_plus_marker']['r']:+.2f} | marker|A+R {e['marker_dementia_A_plus_response']['r']:+.2f}")
        print("      unadjusted vs", {x: round(v, 2) for x, v in e["unadjusted_marker_spearman_with"].items()})
        print("      genes", e["genes_used_union"][:25])
    print(json.dumps(res["_together"], indent=1))
