"""Robustness of the dementia association (plan section 5.8) and secondary outcomes.

Each variant re-runs the response pipeline with one change and reports the partial Spearman correlation of
the consensus response with dementia given covariate sets A, B and C (Freedman-Lane p, bootstrap
interval), without the direction nulls. Further rows come from the stored main run: each region and each
subclass left out, class-level responses, ADNC High donors only, C without NeuN density, cognitive scores,
and the replicate chemistry.
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm, response as rs

OTHERS = [r for r in cm.REGIONS if r not in cm.CORE]


def stat_rows(label, R, don, covsets=cm.COVSETS, outcome="dementia", extra=(), subset=None, nperm=10000, nboot=1000):
    rows = []
    for name, cov in covsets.items():
        cov = list(cov) + list(extra)
        d = pd.concat([R.rename("R"), don[[outcome] + cov]], axis=1).dropna()
        if subset is not None: d = d[d.index.isin(subset)]
        if len(d) < len(cov) + 12: continue
        x, y, Z = d.R.values, d[outcome].values, d[cov].values
        r, p = cm.freedman_lane(x, y, Z, nperm=nperm)
        ci = cm.boot_ci(lambda ix: cm.partial_spearman(x[ix], y[ix], Z[ix]), len(d), nboot=nboot)
        rows.append({"variant": label, "outcome": outcome, "covariates": name, "n": len(d), "r": r, "lo": ci[0], "hi": ci[1], "p": p})
    return rows


def replicate(tag, don):
    """Scores of the second chemistry with the directions of the main run (fold of the donor)."""
    fold_of = cm.folds(don.index); rows = []
    for c in cm.primary_subclasses():
        try:
            L, g, genes = cm.load_subclass(c)
            Lr, gr, _ = cm.load_subclass(c, kind="rep", genes_keep=genes)
        except FileNotFoundError:
            continue
        W = pd.read_csv(f"{cm.OUT}/{tag}/weights_{c}.csv", index_col=0)
        Vr = cm.region_resid(Lr, gr, [], min_extra=15); gi = pd.Series(np.arange(len(genes)), index=genes)
        sc = np.full(len(gr), np.nan); fo = fold_of.reindex(gr.donor).values
        for f in range(5):
            w = W.iloc[:, f].dropna(); idx = gi.reindex(w.index).values; te = (fo == f) & ~np.isnan(Vr[:, 0])
            sc[te] = Vr[te][:, idx] @ w.values / np.abs(w.values).sum()
        D = rs.deviation(sc[:, None], gr, rs.DEV_COV, min_n=15)[:, 0]
        rows.append(pd.DataFrame({"subclass": c, "donor": gr.donor.values, "region": gr.region.values, "D_rep": D}))
    rep = pd.concat(rows).dropna()
    main = pd.read_csv(f"{cm.OUT}/{tag}/sample_scores.csv")
    m = rep.merge(main[["subclass", "donor", "region", "D"]], on=["subclass", "donor", "region"]).dropna()
    out = {"cells_with_both": int(len(m)), "cell_level_r": float(m.D_rep.corr(m.D))}
    a = m.groupby("donor")[["D_rep", "D"]].mean(); n = m.groupby("donor").size(); a = a[n >= 10]
    out["donor_level_n"] = int(len(a)); out["donor_level_r_same_cells"] = float(a.D_rep.corr(a.D))
    R = pd.read_csv(f"{cm.OUT}/{tag}/donor_response.csv", index_col=0)["R"]
    j = a.join(R).dropna(); out["donor_level_r_with_R"] = float(j.D_rep.corr(j.R))
    d = j.join(don[["dementia"] + cm.COV_A]).dropna()
    out["dementia_partial_A_rep"] = [cm.partial_spearman(d.D_rep.values, d.dementia.values, d[cm.COV_A].values), int(len(d))]
    out["dementia_partial_A_main_same_donors"] = [cm.partial_spearman(d.D.values, d.dementia.values, d[cm.COV_A].values), int(len(d))]
    return out


if __name__ == "__main__":
    tag = "main"; out = f"{cm.OUT}/robustness"; os.makedirs(out, exist_ok=True)
    don = cm.load_donors(); prim = cm.primary_subclasses()
    variants = {
        "supertype_pcs": dict(extra_cov=("st1", "st2")),
        "supertype_standardized": dict(kind="std"),
        "ph_rin": dict(extra_cov=("ph", "RIN")),
        "no_severe_donors": dict(drop_severe=True),
        "top200": dict(ntop=200), "top1000": dict(ntop=1000),
        "min20_nuclei": dict(min_nuc=20, subclasses=prim), "min100_nuclei": dict(min_nuc=100, subclasses=prim),
        "direction_on_at8": dict(target="at8"),
        "noncore_regions_only": dict(cons_regions=tuple(OTHERS)),
    }
    rows = []; done = {}
    if os.path.exists(f"{out}/robustness.csv"):
        prev = pd.read_csv(f"{out}/robustness.csv"); rows = prev.to_dict("records"); done = set(prev.variant)
    for name, kw in variants.items():
        if name in done: continue
        res, R, long = rs.run(f"rob_{name}", B1=0, B2=0, B1c=0, nperm=10, nboot=10, save=False, verbose=False, **kw)
        rows += stat_rows(name, R, don)
        pd.DataFrame(rows).to_csv(f"{out}/robustness.csv", index=False)
        print(name, [(r["covariates"], round(r["r"], 3), round(r["p"], 4), r["n"]) for r in rows if r["variant"] == name], flush=True)
    # ---- from the stored main run
    Dreal = np.load(f"{cm.OUT}/{tag}/Dreal.npy"); cells = pd.read_csv(f"{cm.OUT}/{tag}/cells.csv"); donors = np.array(sorted(don.index))
    R = pd.read_csv(f"{cm.OUT}/{tag}/donor_response.csv", index_col=0)["R"]

    def cons(mask):
        sub = Dreal[:, np.where(mask)[0]]; n = (~np.isnan(sub)).sum(1)
        return pd.Series(np.where(n >= 0.5 * sub.shape[1], np.nansum(sub, 1) / np.maximum(n, 1), np.nan), index=donors)

    core = cells.region.isin(cm.CORE).values
    extra = []
    extra += stat_rows("main", R, don)
    for r in cm.CORE: extra += stat_rows(f"without_region_{r}", cons(core & (cells.region != r).values), don)
    for r in cm.CORE: extra += stat_rows(f"only_region_{r}", cons((cells.region == r).values), don, covsets={"A": cm.COV_A})
    for c in prim: extra += stat_rows(f"without_subclass_{c}", cons(core & (cells.subclass != c).values), don, covsets={"A": cm.COV_A}, nboot=200)
    for c in prim: extra += stat_rows(f"only_subclass_{c}", cons(core & (cells.subclass == c).values), don, covsets={"A": cm.COV_A, "C": cm.COV_C}, nboot=200)
    for cl in ["excitatory", "inhibitory", "astrocyte", "microglia-PVM", "oligodendrocyte", "OPC"]:
        extra += stat_rows(f"class_{cl}", cons(core & cells.subclass.map(cm.CLASS).eq(cl).values), don)
    extra += stat_rows("adnc_high_only", R, don, covsets={"A": cm.COV_A}, subset=don.index[don.adnc == 3])
    extra += stat_rows("adnc_not_high", R, don, covsets={"A": cm.COV_A}, subset=don.index[don.adnc < 3])
    extra += stat_rows("C_without_neun", R, don, covsets={"C-neun": [k for k in cm.COV_C if k != "q_neun"]})
    extra += stat_rows("plus_apoe_ph_rin_educ", R, don, extra=("apoe4", "ph", "RIN", "educ"))
    extra += stat_rows("unadjusted", R, don, covsets={"none": []})
    extra += stat_rows("mmse", R, don, outcome="mmse", extra=("mmse_int",))
    extra += stat_rows("casi", R, don, outcome="casi", extra=("casi_int",))
    extra += stat_rows("mmse_within_2y", R, don, outcome="mmse", extra=("mmse_int",), subset=don.index[don.mmse_int <= 24])
    pd.DataFrame(extra).to_csv(f"{out}/robustness_main_run.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(pd.DataFrame(extra).round(3).to_string())
    rep = replicate(tag, don); json.dump(rep, open(f"{out}/replicate_chemistry.json", "w"), indent=1); print(rep)
    # association of R with donor covariates
    cv = ["ph", "RIN", "PMI", "age", "female", "apoe4", "educ", "brain_wt", "cps_global", "braak", "thal", "cerad", "late", "lewy", "caa", "arterio",
          "q_at8", "q_a6e10", "q_tdp", "q_asyn", "q_neun", "q_gfap", "q_iba1", "severe", "adrc", "dementia", "mmse", "casi"]
    a = pd.DataFrame({k: [float(R.corr(don[k], method="spearman")), int(pd.concat([R, don[k]], axis=1).dropna().shape[0])] for k in cv}, index=["spearman", "n"]).T
    a.to_csv(f"{out}/response_vs_covariates.csv"); print(a.round(3).T.to_string())
