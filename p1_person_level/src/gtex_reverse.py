"""Death-class signature carried from GTEx to SEA-AD (exploratory; GTEX_CHECK_PLAN.md, part G3).

Question: does the manner of death, as far as a GTEx expression signature can represent it, carry the agreement
  of the response across cell types or its association with dementia?
Method: signature = the 100 genes most increased and the 100 most decreased in slow against fast deaths
  (donor means over the GTEx cortical tissues; gtex_axis.py), among genes measured in at least 15 SEA-AD
  subclasses; a second signature for ventilator against fast. A third signature, added after the first run,
  defines the axis in GTEx alone: the 100 genes that move most against, minus the 100 that move most with,
  the mean of CIRBP and RBM3 across GTEx donors (cortical tissues). In SEA-AD the deviation of every gene is
  computed as for the response (within-region residual on CPS_Global, age, sex, PMI, genes detected);
  score of a sample = mean of the increased genes minus mean of the decreased genes; donor value = mean over
  CORE regions, then over subclasses. Reference for the agreement and for the dementia associations: 300
  random signed sets of the same size (100 genes per side) scored in the same way. Variants of the GTEx axis:
  50 or 200 genes per side, CIRBP or RBM3 alone as anchor, all 13 brain tissues.
Inputs: aggregated counts, main response run, gtex/gtex_gene_death_class.csv, gtex/gtex_gene_cold_shock.csv,
  systemic_state_donor.csv.
Outputs: gtex/gtex_reverse.json, gtex_reverse_donor.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm
from response import DEV_COV, deviation, pair_types, agreement
from axis_decomposition import remove
from systemic_state import fl, DONORVARS

NSIDE = 100; NRAND = 300; MINSIDE = 30

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/gtex"; rng = np.random.default_rng(cm.SEED + 23)
    gd = pd.read_csv(f"{out}/gtex_gene_death_class.csv").set_index("gene"); universe = np.array(gd.index)
    sets = {}
    for nm, col in (("slow_death", "d_slow_vs_fast"), ("ventilator", "d_ventilator_vs_fast")):
        o = gd[col].sort_values(); sets[nm] = (list(o.index[-NSIDE:]), list(o.index[:NSIDE]))
    o = gd.sea_ad_mean_r.sort_values(); sets["response_signature"] = (list(o.index[-NSIDE:]), list(o.index[:NSIDE]))   # positive control of the method
    # axis defined in GTEx alone (added after the first run): genes that move against, minus genes that move with, CIRBP and RBM3 across GTEx donors
    CS = pd.read_csv(f"{out}/gtex_gene_cold_shock.csv").set_index("gene").drop(["CIRBP", "RBM3"], errors="ignore")
    def cold(col, n): cs = CS[col].dropna().sort_values(); return (list(cs.index[:n]), list(cs.index[-n:]))
    sets["gtex_cold_shock_axis"] = cold("r_with_cold_shock_anchor", NSIDE)
    sets["gtex_cold_shock_axis_50_per_side"] = cold("r_with_cold_shock_anchor", 50); sets["gtex_cold_shock_axis_200_per_side"] = cold("r_with_cold_shock_anchor", 200)
    sets["gtex_cold_shock_axis_cirbp_only"] = cold("r_with_cirbp", NSIDE); sets["gtex_cold_shock_axis_rbm3_only"] = cold("r_with_rbm3", NSIDE)
    sets["gtex_cold_shock_axis_all_tissues"] = cold("r_with_anchor_all_tissues", NSIDE)
    rand = [rng.choice(universe, 2 * NSIDE, replace=False) for _ in range(NRAND)]
    don = cm.load_donors(); subs = cm.primary_subclasses(); donors = np.array(sorted(don.index))
    R = pd.read_csv(f"{cm.OUT}/{tag}/donor_response.csv", index_col=0)["R"].reindex(donors)
    Dreal = np.load(f"{cm.OUT}/{tag}/Dreal.npy"); cells = pd.read_csv(f"{cm.OUT}/{tag}/cells.csv")
    per = {k: [] for k in sets}; icc = {k: [] for k in sets}; loo = {k: [] for k in sets}; nused = {k: [] for k in sets}
    rnum = np.zeros((len(donors), NRAND)); rden = np.zeros((len(donors), NRAND))
    for c in subs:
        L, g, genes = cm.load_subclass(c); V0 = cm.region_resid(L, g, []); core = np.isin(g.region.values, cm.CORE) & ~np.isnan(V0[:, 0])
        gi = pd.Series(np.arange(len(genes)), index=genes); ui = gi.reindex(universe); present = ui.notna().values
        D = np.full((len(g), len(universe)), np.nan); D[:, present] = deviation(V0[:, ui[present].astype(int).values], g, DEV_COV)
        col = pd.Series(np.arange(len(universe)), index=universe)
        oth = np.where((cells.subclass != c) & cells.region.isin(cm.CORE))[0]; Rm = pd.Series(np.nanmean(Dreal[:, oth], 1), index=donors)
        gg = g[core]; cnt = gg.groupby("donor").size(); keep = gg.donor.isin(cnt[cnt >= 2].index).values
        def sc(pos, neg):
            a = col.reindex(pos).values; b = col.reindex(neg).values; a = a[present[a]]; b = b[present[b]]
            if min(len(a), len(b)) < MINSIDE: return None, 0
            return np.nanmean(D[:, a], 1) - np.nanmean(D[:, b], 1), min(len(a), len(b))
        for k, (pos, neg) in sets.items():
            v, n = sc(pos, neg)
            if v is None: continue
            nused[k].append(n); okv = core & ~np.isnan(v)
            per[k].append(pd.Series(v[okv], index=g.donor.values[okv]).groupby(level=0).mean().rename(c))
            vv = v[core][keep]; dd = gg.donor.values[keep]; m = ~np.isnan(vv)
            icc[k].append(float(cm.icc_unbalanced(vv[m][:, None], pd.factorize(dd[m])[0])[0]))
            d = pd.concat([per[k][-1], Rm.rename("R")], axis=1).dropna(); loo[k].append(float(d.iloc[:, 0].corr(d.R, method="spearman")))
        for j, pick in enumerate(rand):
            v, n = sc(pick[:NSIDE], pick[NSIDE:])
            if v is None: continue
            okv = core & ~np.isnan(v); s = pd.Series(v[okv], index=g.donor.values[okv]).groupby(level=0).mean().reindex(donors)
            rnum[:, j] += s.fillna(0).values; rden[:, j] += s.notna().values
        print(c, {k: nused[k][-1] for k in sets if nused[k]}, flush=True)
    Rnd = rnum / np.where(rden < 0.5 * len(subs), np.nan, rden)
    ci = np.where(cells.region.isin(cm.CORE))[0]; Dc = Dreal[:, ci]; types = pair_types([tuple(x) for x in cells.iloc[ci].values])
    names = ["same_subclass_other_region", "other_subclass_same_region", "other_subclass_other_region"]
    ref = np.array([agreement(remove(Dc, Rnd[:, [j]]), types)[2] for j in range(NRAND)])
    rr = np.array([abs(pd.Series(Rnd[:, j]).corr(pd.Series(R.values), method="spearman")) for j in range(NRAND)])
    res = {"agreement_observed": dict(zip(names, [float(x) for x in agreement(Dc, types)])),
           "random_signed_sets": {"n": NRAND, "donor_share_after_removal_q05_q50_q95_min": [float(x) for x in (*np.quantile(ref, [.05, .5, .95]), ref.min())],
                                  "abs_spearman_with_response_q50_q95_max": [float(x) for x in (*np.quantile(rr, [.5, .95]), rr.max())]}}
    # dementia: the same partial correlations with a random signed set in place of the signature
    rdem = {nm: [] for nm in cm.COVSETS}; rmed = {nm: [] for nm in cm.COVSETS}
    for j in range(NRAND):
        v = pd.Series(Rnd[:, j], index=donors, name="s")
        for nm, cv in cm.COVSETS.items():
            d = pd.concat([v, R.rename("R"), don[["dementia"] + cv]], axis=1).dropna()
            rdem[nm].append(cm.partial_spearman(d.s.values, d.dementia.values, d[cv].values)); rmed[nm].append(cm.partial_spearman(d.R.values, d.dementia.values, d[cv + ["s"]].values))
    rdem = {k: np.array(v) for k, v in rdem.items()}; rmed = {k: np.array(v) for k, v in rmed.items()}
    for nm in cm.COVSETS:
        res["random_signed_sets"][f"abs_score_dementia_{nm}_q50_q95_max"] = [float(x) for x in (*np.quantile(np.abs(rdem[nm]), [.5, .95]), np.abs(rdem[nm]).max())]
        res["random_signed_sets"][f"response_dementia_{nm}_plus_score_min_q05_q50"] = [float(x) for x in (rmed[nm].min(), *np.quantile(rmed[nm], [.05, .5]))]
    cons = {}
    for k in sets:
        P = pd.concat(per[k], axis=1); v = P.mean(1)[P.notna().sum(1) >= 0.5 * P.shape[1]].rename(k).reindex(donors); cons[k] = v
        a = agreement(remove(Dc, v.values[:, None]), types)
        e = {"n_subclasses": int(P.shape[1]), "genes_per_side_used_median": float(np.median(nused[k])), "icc_core_median": float(np.median(icc[k])),
             "spearman_with_response_other_subclasses_mean": float(np.mean(loo[k])), "spearman_with_response_other_subclasses_range": [float(np.min(loo[k])), float(np.max(loo[k]))],
             "spearman_consensus_with_R": float(pd.concat([v, R], axis=1).dropna().corr(method="spearman").iloc[0, 1]),
             "abs_spearman_with_R_p_within_random": float(((rr >= abs(pd.concat([v, R], axis=1).dropna().corr(method="spearman").iloc[0, 1])).sum() + 1) / (NRAND + 1)),
             "agreement_after_removal": dict(zip(names, [float(x) for x in a])), "donor_share_after_removal_p_lower": float(((ref <= a[2]).sum() + 1) / (NRAND + 1))}
        for nm, cv in cm.COVSETS.items():
            d = pd.concat([v, R.rename("R"), don[["dementia"] + cv]], axis=1).dropna()
            e[f"score_dementia_{nm}"] = fl(d[k].values, d.dementia.values, d[cv].values)
            e[f"response_dementia_{nm}"] = fl(d.R.values, d.dementia.values, d[cv].values)
            e[f"response_dementia_{nm}_plus_score"] = fl(d.R.values, d.dementia.values, d[cv + [k]].values)
            e[f"score_dementia_{nm}_plus_response"] = fl(d[k].values, d.dementia.values, d[cv + ["R"]].values)
            e[f"score_dementia_{nm}_p_within_random"] = cm.emp_p(e[f"score_dementia_{nm}"]["r"], rdem[nm])
            e[f"response_dementia_{nm}_plus_score_p_lower_within_random"] = float(((rmed[nm] <= e[f"response_dementia_{nm}_plus_score"]["r"]).sum() + 1) / (NRAND + 1))
        d = pd.concat([v, don[DONORVARS]], axis=1); e["score_spearman_with"] = {x: float(d[k].corr(d[x], method="spearman")) for x in DONORVARS}
        res[k] = e
    C = pd.DataFrame(cons); C.join(R.rename("R")).to_csv(f"{out}/gtex_reverse_donor.csv")
    M = pd.read_csv(f"{cm.OUT}/systemic_state/systemic_state_donor.csv", index_col=0).reindex(donors)
    res["spearman_with_sea_ad_markers"] = {k: {m: float(C[k].corr(M[m], method="spearman")) for m in ("CIRBP", "heat_shock", "osmotic", "glucocorticoid", "oxidative_phosphorylation")} for k in sets}
    res["spearman_between_scores"] = C.corr(method="spearman").round(3).to_dict()
    json.dump(res, open(f"{out}/gtex_reverse.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
