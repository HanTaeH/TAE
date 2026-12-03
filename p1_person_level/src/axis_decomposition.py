"""What the consensus response is made of (exploratory; added after the first results, see CHANGELOG.md).

Questions and methods:
  1. How much of the agreement across regions and cell types is carried by one donor-level axis? The donor
     value of a marker (systemic_state.py) is regressed out of every cell (subclass x region) of the
     deviation matrix and the agreement by pair type is recomputed. Reference: the same with the donor value
     of each of 300 random single genes expressed in all primary subclasses.
  2. Is the response the leading person-level axis of expression? Spearman correlation of the response with
     the first five person-level components of each subclass (person_share.py) and the rank of the absolute
     CIRBP loading on each component.
  3. Which covariate lowers the dementia association? Partial Spearman of the response with dementia given
     set A plus one covariate, and plus groups of covariates.
Inputs: main response run, person_share outputs, systemic_state_donor.csv, aggregated counts.
"""
import os, sys, json, glob
import numpy as np, pandas as pd
import common as cm
from response import DEV_COV, deviation, pair_types, agreement

GROUPS = {"AD staging (braak, thal, cerad)": ["braak", "thal", "cerad"],
          "AD staging and CPS amyloid, tau": ["cps_global_ab", "cps_global_tau", "braak", "thal", "cerad"],
          "other proteinopathies (late, lewy)": ["late", "lewy"], "vascular (caa, arterio)": ["caa", "arterio"],
          "late, lewy, caa, arterio": ["late", "lewy", "caa", "arterio"], "set B": cm.COV_B[4:], "set B and neuron density": cm.COV_B[4:] + ["q_neun"],
          "set B and quantitative pathology without neuron density": cm.COV_B[4:] + ["q_at8", "q_a6e10", "q_tdp", "q_asyn"], "set C": cm.COV_C[4:]}
SINGLE = ["cps_global_ab", "cps_global_tau", "braak", "thal", "cerad", "adnc", "late", "lewy", "caa", "arterio", "q_at8", "q_a6e10", "q_tdp", "q_asyn",
          "q_neun", "q_gfap", "q_iba1", "severe", "brain_wt", "apoe4", "RIN", "ph", "educ"]


def remove(D, X):
    """Residual of every column of D (donors x cells, NaN allowed) on the donor-level columns of X."""
    E = np.full(D.shape, np.nan); okx = ~np.isnan(X).any(1)
    for j in range(D.shape[1]):
        ok = ~np.isnan(D[:, j]) & okx
        if ok.sum() < 30: continue
        Z = np.column_stack([np.ones(ok.sum()), X[ok]]); E[ok, j] = D[ok, j] - Z @ np.linalg.lstsq(Z, D[ok, j], rcond=None)[0]
    return E


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/systemic_state"; os.makedirs(out, exist_ok=True)
    don = cm.load_donors(); donors = np.array(sorted(don.index)); subs = cm.primary_subclasses()
    Dreal = np.load(f"{cm.OUT}/{tag}/Dreal.npy"); cells = pd.read_csv(f"{cm.OUT}/{tag}/cells.csv")
    R = pd.read_csv(f"{cm.OUT}/{tag}/donor_response.csv", index_col=0)["R"].reindex(donors)
    M = pd.read_csv(f"{out}/systemic_state_donor.csv", index_col=0).reindex(donors)
    ci = np.where(cells.region.isin(cm.CORE))[0]; D = Dreal[:, ci]; types = pair_types([tuple(x) for x in cells.iloc[ci].values])
    names = ["same_subclass_other_region", "other_subclass_same_region", "other_subclass_other_region"]
    res = {"agreement_observed": dict(zip(names, agreement(D, types)))}
    # ---- 1. agreement after removing a marker
    four = ["CIRBP", "heat_shock", "osmotic", "glucocorticoid"]; res["agreement_without"] = {}
    for nm, cols in {**{k: [k] for k in four + ["oxidative_phosphorylation"]}, "four_markers": four}.items():
        E = remove(D, M[cols].values); a = agreement(E, types)
        share = [1 - np.nanvar(E[:, j]) / np.nanvar(D[~np.isnan(E[:, j]), j]) for j in range(D.shape[1]) if np.isfinite(E[:, j]).any()]
        res["agreement_without"][nm] = {**dict(zip(names, a)), "median_share_of_cell_variance_removed": float(np.median(share))}
    rng = np.random.default_rng(cm.SEED + 11); data = {}
    for c in subs:
        L, g, genes = cm.load_subclass(c); data[c] = (cm.region_resid(L, g, []), g, genes)
    universe = np.array(sorted(set.intersection(*[set(v[2]) for v in data.values()]))); pick = rng.choice(universe, 300, replace=False)
    num = np.zeros((len(donors), 300)); den = np.zeros((len(donors), 300))
    for c in subs:
        V0, g, genes = data[c]; idx = pd.Series(np.arange(len(genes)), index=genes).reindex(pick).values
        core = np.isin(g.region.values, cm.CORE) & ~np.isnan(V0[:, 0])
        dm = pd.DataFrame(deviation(V0[:, idx], g, DEV_COV)[core], index=g.donor.values[core]).groupby(level=0).mean().reindex(donors)
        num += dm.fillna(0).values; den += dm.notna().values
    G = num / np.where(den == 0, np.nan, den)
    ref = np.array([agreement(remove(D, G[:, [j]]), types)[2] for j in range(300)])
    rr = np.array([abs(pd.Series(G[:, j]).corr(pd.Series(R.values), method="spearman")) for j in range(300)])
    obs = res["agreement_without"]["CIRBP"]["other_subclass_other_region"]
    rc = abs(M["CIRBP"].corr(R, method="spearman"))
    res["random_single_gene_reference"] = {"n_genes": 300, "cirbp_abs_spearman_with_response": float(rc), "share_of_random_genes_at_least_as_correlated": float((rr >= rc).mean()),
                                           "donor_share_after_removal_q05_q50_q95_min": [float(x) for x in (*np.quantile(ref, [.05, .5, .95]), ref.min())],
                                           "p_cirbp_lower": float(((ref <= obs).sum() + 1) / 301), "abs_spearman_with_response_q50_q95_max": [float(x) for x in (*np.quantile(rr, [.5, .95]), rr.max())]}
    # ---- 2. alignment with the person-level components
    rows = []
    for f in sorted(glob.glob(f"{cm.OUT}/person_share/axes_*.csv")):
        c = os.path.basename(f)[5:-4]
        if c.startswith("loadings"): continue
        A = pd.read_csv(f, index_col=0); d = A.join(R.rename("R")).dropna(); pcs = [f"PC{k}" for k in range(1, 6)]
        Z = np.column_stack([np.ones(len(d)), d[pcs].values]); e = d.R.values - Z @ np.linalg.lstsq(Z, d.R.values, rcond=None)[0]
        row = {"subclass": c, "n": int(len(d)), **{f"rho_{k}": float(d[k].corr(d.R, method="spearman")) for k in pcs}, "r2_five_components": float(1 - (e ** 2).sum() / ((d.R - d.R.mean()) ** 2).sum())}
        Ld = pd.read_csv(f"{cm.OUT}/person_share/axes_loadings_{c}.csv.gz", index_col=0)
        if "CIRBP" in Ld.index:
            for k in pcs: row[f"cirbp_abs_loading_percentile_{k}"] = float((Ld[k].abs() <= abs(Ld.at["CIRBP", k])).mean())
        rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(f"{out}/response_vs_person_components.csv", index=False)
    lead = T[["rho_PC1", "rho_PC2"]].abs().max(1); top = T[["cirbp_abs_loading_percentile_PC1", "cirbp_abs_loading_percentile_PC2"]].max(1)
    res["person_components"] = {"median_abs_rho_PC1": float(T.rho_PC1.abs().median()), "median_abs_rho_PC2": float(T.rho_PC2.abs().median()),
                                "abs_rho_with_PC1_or_PC2_min_median_max": [float(lead.min()), float(lead.median()), float(lead.max())],
                                "median_r2_five_components": float(T.r2_five_components.median()), "subclasses_with_cirbp_in_top_5_percent_of_PC1_or_PC2": int((top >= 0.95).sum()), "n_subclasses": int(len(T))}
    # ---- 3. which covariate lowers the dementia association
    def ps(cov):
        d = pd.concat([R.rename("R"), don[["dementia"] + cov]], axis=1).dropna()
        return {"r": cm.partial_spearman(d.R.values, d.dementia.values, d[cov].values), "n": int(len(d))}
    res["dementia_given_A_plus"] = {"nothing": ps(cm.COV_A), **{k: ps(cm.COV_A + [k]) for k in SINGLE}, **{k: ps(cm.COV_A + v) for k, v in GROUPS.items()}}
    json.dump(res, open(f"{out}/axis_decomposition.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "dementia_given_A_plus"}, indent=1))
    print({k: round(v["r"], 3) for k, v in res["dementia_given_A_plus"].items()})
