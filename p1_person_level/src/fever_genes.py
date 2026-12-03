"""Do genes tied to fever before death in another cohort lie on the person-level axis? (exploratory)

Added after the literature check (see CHANGELOG.md). Dai et al. 2021 (Front Neurosci 15:614142) compared
ROSMAP brains by the recorded terminal state; fever had the largest footprint, and eleven genes stayed
associated with fever after correction for cell-type proportions (FEVER below, copied from the text of the
paper; the direction of each gene is not given there).
Question: where do these genes lie (a) among all genes ranked by their correlation with the response in
  SEA-AD and (b) among all genes ranked by their correlation with the CIRBP and RBM3 anchor across GTEx
  donors (cortical tissues)?
Method: (a) rank percentile of the mean correlation with the response among all genes that have a value
  (genes measured in few subclasses included). Statistic: number of fever genes in the outer tenths (no
  direction is predicted, because the paper gives none). Reference: 100,000 random gene sets, each gene
  matched to a fever gene by the number of subclasses in which it is measured (the mean over few
  subclasses is noisier). (b) the same in GTEx: genes that pass the expression filter in the three
  cortical tissues, donor means of the standardized residuals (gtex_axis.load), correlation with the
  anchor; random sets matched by decile of mean expression. CIRBP and RBM3 are left out of (b) because
  they are the anchor; (a) is also given without them.
  The tenth was chosen after a first look at the positions, so the count is also given for the outer
  twentieths and fifths, together with a statistic without a threshold (mean distance of the rank
  percentile from the middle), each against the same random sets.
Inputs: programs/gene_correlation_with_response.csv.gz, GTEx arrays (P1_GTEX).
Outputs: gtex/fever_genes.json, fever_genes.csv.
"""
import json
import numpy as np, pandas as pd
import common as cm
import gtex_axis as ga

FEVER = ["CRELD1", "AHSA1", "MKNK2", "STIP1", "CDK2AP2", "NQO1", "RBM3", "PCBD1", "CIRBP", "AUP1", "FKBP4"]
COLD = ["CIRBP", "RBM3"]
NR = 100000
THR = (0.05, 0.1, 0.2)


def draws(rng, pct, strata, genes):
    """Rank percentiles of random gene sets, each gene matched to one of `genes` by stratum (NR x genes)."""
    pools = {s: pct[strata == s].values for s in np.unique(strata[genes].values)}
    return np.column_stack([rng.choice(pools[strata[g]], NR) for g in genes])


def summary(rng, pct, strata, genes):
    p = pct[genes].values; d = draws(rng, pct, strata, genes); pv = lambda ref, obs: float(((ref >= obs).sum() + 1) / (NR + 1))
    out = {"genes_with_a_value": len(genes), "genes_ranked": int(len(pct))}
    for t in THR:
        obs = int(((p <= t) | (p >= 1 - t)).sum()); ref = ((d <= t) | (d >= 1 - t)).sum(1)
        out[f"outer_{t}"] = {"observed": obs, "random_matched_mean": float(ref.mean()), "p_random_at_least_as_many": pv(ref, obs)}
    obs = float(np.abs(p - 0.5).mean()); ref = np.abs(d - 0.5).mean(1)
    out["mean_distance_from_middle"] = {"observed": obs, "random_matched_mean": float(ref.mean()), "random_matched_max": float(ref.max()), "p_random_at_least_as_far": pv(ref, obs)}
    out["below_tenth"] = [x for x in genes if pct[x] <= 0.1]; out["above_ninth_tenth"] = [x for x in genes if pct[x] >= 0.9]
    return out


if __name__ == "__main__":
    out = f"{cm.OUT}/gtex"; rng = np.random.default_rng(cm.SEED + 25); res = {"fever_genes": FEVER, "source": "Dai et al. 2021, Front Neurosci 15:614142"}
    # (a) SEA-AD: correlation of each gene with the response
    g = pd.read_csv(f"{cm.OUT}/programs/gene_correlation_with_response.csv.gz", index_col=0)
    g = g[g.mean_r.notna() & ~g.index.isin(list(cm.SEXG))]; pa = g.mean_r.rank(pct=True); na = g.n_subclasses.astype(int)
    T = pd.DataFrame(index=FEVER); T["sea_ad_subclasses_measured"] = na.reindex(FEVER); T["sea_ad_mean_r"] = g.mean_r.reindex(FEVER); T["sea_ad_percentile"] = pa.reindex(FEVER)
    T["sea_ad_percentile_same_number_of_subclasses"] = pd.Series({x: float((g.mean_r[na == na[x]] <= g.mean_r[x]).mean()) for x in FEVER if x in g.index})
    for tag, gs in (("all", [x for x in FEVER if x in g.index]), ("without_cirbp_rbm3", [x for x in FEVER if x in g.index and x not in COLD])):
        res[f"sea_ad_{tag}"] = summary(rng, pa, na, gs)
    # (b) GTEx: correlation of each gene with the CIRBP and RBM3 anchor across donors (cortical tissues)
    G = pd.read_csv(f"{ga.GT}/genes.csv").set_index("symbol"); ok = G[["pass_" + t for t in ga.CORT]].all(axis=1) & ~G.index.isin(list(cm.SEXG))
    genes = np.array(G.index[ok]); E, S = ga.load(ga.CORT, genes); M = pd.DataFrame(E, index=S.donor.values, columns=genes).groupby(level=0).mean()
    a = M[COLD].mean(axis=1); r = pd.Series(cm.zs(M.values).T @ ((a.values - a.mean()) / a.std(ddof=1)) / (len(a) - 1), index=genes)
    rest = r.drop(COLD); pg = rest.rank(pct=True); dec = pd.Series(pd.qcut(np.log2(G.mean_tpm.reindex(rest.index).values + 1), 10, labels=False), index=rest.index)
    T["gtex_r_with_cold_anchor"] = r.reindex(FEVER); T["gtex_percentile"] = pg.reindex(FEVER)
    gs = [x for x in FEVER if x in pg.index]
    res["gtex_without_cirbp_rbm3"] = {"donors": int(len(M)), **summary(rng, pg, dec, gs), "median_r_with_anchor": float(r[gs].median())}
    T.index.name = "gene"; T.to_csv(f"{out}/fever_genes.csv")
    json.dump(res, open(f"{out}/fever_genes.json", "w"), indent=1)
    print(T.round(3).to_string()); print(json.dumps(res, indent=1))
