"""External check of the person-level axis in GTEx brain tissue (exploratory; GTEX_CHECK_PLAN.md, parts G1 and G2).

Questions: does the gene signature of the SEA-AD consensus response form an axis in an independent cohort,
  is that axis shared across the brain regions of a person, and does it follow the manner of death?
Method: TPM is rescaled to the sum over non-mitochondrial genes (see CHANGELOG.md: mitochondrial transcripts
  take 17 to 85% of TPM and made one global factor of all nuclear genes; the first run with plain TPM is kept
  as 'as_planned_tpm'). Within tissue, log2(TPM+1) is residualized on RIN, ischemic time (and its square),
  age and sex and standardized per gene. Sample score = mean of the positive signature genes minus mean of
  the negative ones; donor score = mean over the donor's tissues. Reference: random signatures of the same
  size matched by decile of mean expression. Death class from the Hardy scale: fast (1, 2), intermediate (3),
  slow (4), ventilator (0). Besides the planned difference in the mean, the spread of the donor score in each
  death class is compared (log ratio of standard deviations) against the same random signatures.
Inputs: arrays written by gtex_prepare.py (P1_GTEX), programs/gene_correlation_with_response.csv.gz.
Outputs: gtex/gtex_axis.json, gtex_donor_scores.csv, gtex_gene_death_class.csv, gtex_signature.csv,
  gtex_tissue_score_correlation.csv, gtex_donor_components.csv, gtex_gene_cold_shock.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm
from gtex_prepare import TISSUES

GT = os.environ.get("P1_GTEX", "p1/gtex")
CORT = ["brain_cortex", "brain_frontal_cortex_ba9", "brain_anterior_cingulate_cortex_ba24"]
BASE = ["rin", "isch", "isch2", "age", "female"]
CLASSMARK = {"neuron": ["SNAP25", "SYT1", "RBFOX3", "STMN2", "GAD1", "SLC17A7"], "astrocyte": ["GFAP", "AQP4", "SLC1A2", "SLC1A3", "ALDH1L1"],
             "oligodendrocyte": ["MBP", "MOG", "PLP1", "MOBP", "MAG"], "microglia": ["CX3CR1", "P2RY12", "CSF1R", "C1QB", "TYROBP"],
             "endothelium": ["CLDN5", "FLT1", "VWF", "PECAM1"]}
SINGLE = ["CIRBP", "RBM3", "SLC5A3", "HSPH1", "HSPA1A", "FKBP5"]
NRAND = 1000


def load(tissues, genes, extra=(), norm="nonmt", gt=None):
    """Standardized residual expression per tissue (samples x genes), sample table in the same order.
    norm: 'nonmt' (TPM rescaled to the non-mitochondrial sum), 'tpm' (as downloaded), 'centre' (log values
    centred per sample on the mean over the requested genes)."""
    gt = gt or GT; G = pd.read_csv(f"{gt}/genes.csv"); S = pd.read_csv(f"{gt}/samples.csv")
    row = pd.Series(np.arange(len(G)), index=G.symbol); gi = row.reindex(genes).values.astype(int)
    E = []; T = []
    for t in tissues:
        X = np.load(f"{gt}/expr_{t}.npy").astype(np.float64); s = S[S.tissue == t].reset_index(drop=True)
        if norm == "nonmt": X = np.log2((2 ** X - 1) * (1e6 / s.nonmt_tpm.values)[:, None] + 1)
        s["isch2"] = ((s.isch - s.isch.mean()) / s.isch.std()) ** 2
        Z = [s[BASE].values.astype(float)]
        if "center" in extra: Z.append(pd.get_dummies(s.center, drop_first=True).values.astype(float))
        if "class" in extra:
            for k, ms in CLASSMARK.items(): Z.append(cm.zs(X[:, row.reindex(ms).dropna().astype(int).values]).mean(1)[:, None])
        Z = np.column_stack(Z); Z = Z[:, np.nanstd(Z, 0) > 0]; Z = np.where(np.isnan(Z), np.nanmean(Z, 0), Z)
        Y = X[:, gi]
        if norm == "centre": Y = Y - Y.mean(1, keepdims=True)
        E.append(cm.zs(cm.resid(Y, Z))); T.append(s)
    return np.vstack(E), pd.concat(T, ignore_index=True)


def score(E, pos, neg):
    return E[:, pos].mean(1) - E[:, neg].mean(1)


def tissue_z(v, tis):
    return pd.Series(np.asarray(v, dtype=float)).groupby(np.asarray(tis)).transform(lambda x: (x - x.mean()) / x.std(ddof=1)).values


def cohen_d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def donor_stats(sc, T, rng, nperm=10000):
    """ICC over tissues, donor score, death-class contrasts (permutation p when rng is given)."""
    z = tissue_z(sc, T.tissue); d = pd.DataFrame({"donor": T.donor.values, "z": z, "hardy": T.hardy.values})
    cnt = d.groupby("donor").size(); k = d[d.donor.isin(cnt[cnt >= 2].index)]
    out = {"icc": float(cm.icc_unbalanced(k.z.values[:, None], pd.factorize(k.donor)[0])[0]), "n_donors_icc": int(k.donor.nunique())}
    D = d.groupby("donor").agg(score=("z", "mean"), hardy=("hardy", "first"), n_tissues=("z", "size"))
    def perm_d(a_mask, b_mask):
        v = D.score.values; a = v[a_mask]; b = v[b_mask]; obs = cohen_d(a, b); e = {"d": obs, "n": [int(a_mask.sum()), int(b_mask.sum())]}
        if rng is not None:
            both = np.concatenate([a, b]); na = len(a); c = 0
            for _ in range(nperm):
                p = rng.permutation(both); c += abs(cohen_d(p[:na], p[na:])) >= abs(obs) - 1e-12
            e["p_perm"] = float((c + 1) / (nperm + 1))
        return e
    fast = D.hardy.isin([1, 2]).values
    out["slow_vs_fast"] = perm_d((D.hardy == 4).values, fast); out["ventilator_vs_fast"] = perm_d((D.hardy == 0).values, fast)
    out["intermediate_vs_fast"] = perm_d((D.hardy == 3).values, fast)
    # spread of the donor score by death class (added after the first run, see CHANGELOG.md)
    v = D.score.values; sd = lambda m: float(v[m].std(ddof=1)); mad = lambda m: float(np.median(np.abs(v[m] - np.median(v[m]))))
    slow = (D.hardy == 4).values; inter = (D.hardy == 3).values; vent = (D.hardy == 0).values
    out["spread"] = {"sd_fast": sd(fast), "sd_intermediate": sd(inter), "sd_slow": sd(slow), "sd_ventilator": sd(vent), "log_sd_ratio_slow_fast": float(np.log(sd(slow) / sd(fast))),
                     "log_sd_ratio_intermediate_fast": float(np.log(sd(inter) / sd(fast))), "log_sd_ratio_ventilator_fast": float(np.log(sd(vent) / sd(fast))),
                     "log_mad_ratio_slow_fast": float(np.log(mad(slow) / mad(fast))), "excess_kurtosis": float(pd.Series(v).kurt()), "skewness": float(pd.Series(v).skew())}
    cls = D.hardy.map({1: 0.0, 2: 0.0, 3: 1.0, 4: 2.0}); m = cls.notna().values
    rho = float(pd.Series(D.score.values[m]).corr(pd.Series(cls.values[m]), method="spearman")); out["trend_fast_intermediate_slow"] = {"rho": rho, "n": int(m.sum())}
    if rng is not None:
        x = pd.Series(D.score.values[m]).rank().values; y = pd.Series(cls.values[m]).rank().values
        x = (x - x.mean()) / np.linalg.norm(x - x.mean()); y = y - y.mean(); y /= np.linalg.norm(y)
        null = np.array([x @ rng.permutation(y) for _ in range(nperm)])
        out["trend_fast_intermediate_slow"]["p_perm"] = float(((np.abs(null) >= abs(rho) - 1e-12).sum() + 1) / (nperm + 1))
    return out, D


def by_tissue(T):
    return [np.where(T.tissue.values == t)[0] for t in T.tissue.unique()]


def coherence(E, idx, pos, neg):
    """Planned measure: correlation of the positive-set mean with the negative-set mean (median over tissues)."""
    return float(np.median([np.corrcoef(E[ii][:, pos].mean(1), E[ii][:, neg].mean(1))[0, 1] for ii in idx]))


def score_variance(E, idx, pos, neg):
    """Variance of the signed score across samples (median over tissues); large when the two sides move apart."""
    return float(np.median([np.var(score(E[ii], pos, neg), ddof=1) for ii in idx]))


def gene_d(M, a, b):
    """Standardized difference per gene between donor groups a and b (rows of M)."""
    A = M[a]; B = M[b]; na, nb = len(A), len(B)
    sp = np.sqrt(((na - 1) * A.var(0, ddof=1) + (nb - 1) * B.var(0, ddof=1)) / (na + nb - 2))
    return (A.mean(0) - B.mean(0)) / sp


def matched_random(rng, sig, dec, bydec):
    pick = np.empty(len(sig), dtype=int); used = set()
    for j, gidx in enumerate(sig):
        while True:
            c = int(rng.choice(bydec[dec[gidx]]))
            if c not in used: used.add(c); pick[j] = c; break
    return pick


def run(tissues, extra, nside, rng, tag, pool, res, full=True, norm="nonmt", gt=None):
    genes = np.array(pool.index); E, T = load(tissues, genes, extra, norm, gt); idx = by_tissue(T)
    order = np.argsort(pool.mean_r.values); neg = order[:nside]; pos = order[-nside:]
    sc = score(E, pos, neg); st, D = donor_stats(sc, T, rng)
    e = {"tissues": len(tissues), "samples": int(len(T)), "donors": int(T.donor.nunique()), "genes_in_universe": int(len(genes)), "genes_per_side": int(nside),
         "normalization": norm, "adjustment": BASE + list(extra), "coherence_planned": coherence(E, idx, pos, neg), "score_variance": score_variance(E, idx, pos, neg), **st}
    if full:
        w = pool.mean_r.values - pool.mean_r.values.mean(); stw, _ = donor_stats(E @ w / np.abs(w).sum(), T, None); e["weighted_all_genes"] = stw
        G = pd.read_csv(f"{gt or GT}/genes.csv").set_index("symbol").reindex(genes); dec = pd.qcut(np.log2(G.mean_tpm.values + 1), 10, labels=False)
        bydec = {k: np.where(dec == k)[0] for k in range(10)}; sig = np.concatenate([pos, neg]); ref = {k: [] for k in ("icc", "d", "rho", "dv", "coh", "var", "ss", "si", "sv", "sm", "ku")}
        for _ in range(NRAND):
            pick = matched_random(rng, sig, dec, bydec); a, b = pick[:nside], pick[nside:]
            s2, _ = donor_stats(score(E, a, b), T, None)
            ref["icc"].append(s2["icc"]); ref["d"].append(s2["slow_vs_fast"]["d"]); ref["rho"].append(s2["trend_fast_intermediate_slow"]["rho"])
            ref["dv"].append(s2["ventilator_vs_fast"]["d"]); ref["coh"].append(coherence(E, idx, a, b)); ref["var"].append(score_variance(E, idx, a, b))
            sp = s2["spread"]; ref["ss"].append(sp["log_sd_ratio_slow_fast"]); ref["si"].append(sp["log_sd_ratio_intermediate_fast"]); ref["sv"].append(sp["log_sd_ratio_ventilator_fast"])
            ref["sm"].append(sp["log_mad_ratio_slow_fast"]); ref["ku"].append(sp["excess_kurtosis"])
        ref = {k: np.array(v) for k, v in ref.items()}; q = lambda v, p: [float(x) for x in np.quantile(v, p)]
        e["random_signatures"] = {"n": NRAND, "icc_q05_q50_q95_max": q(ref["icc"], [.05, .5, .95, 1]), "icc_p_higher": float(((ref["icc"] >= e["icc"]).sum() + 1) / (NRAND + 1)),
            "abs_d_slow_fast_q50_q95_max": q(np.abs(ref["d"]), [.5, .95, 1]), "d_slow_fast_p_abs": cm.emp_p(e["slow_vs_fast"]["d"], ref["d"]),
            "abs_trend_q50_q95": q(np.abs(ref["rho"]), [.5, .95]), "trend_p_abs": cm.emp_p(e["trend_fast_intermediate_slow"]["rho"], ref["rho"]),
            "abs_d_ventilator_fast_q50_q95": q(np.abs(ref["dv"]), [.5, .95]), "d_ventilator_fast_p_abs": cm.emp_p(e["ventilator_vs_fast"]["d"], ref["dv"]),
            "coherence_planned_q05_q50_q95": q(ref["coh"], [.05, .5, .95]), "coherence_planned_p_lower": float(((ref["coh"] <= e["coherence_planned"]).sum() + 1) / (NRAND + 1)),
            "score_variance_q50_q95_max": q(ref["var"], [.5, .95, 1]), "score_variance_p_higher": float(((ref["var"] >= e["score_variance"]).sum() + 1) / (NRAND + 1))}
        hi = lambda key, val: float(((ref[key] >= val).sum() + 1) / (NRAND + 1)); sp = e["spread"]
        e["random_signatures"]["spread"] = {"log_sd_ratio_slow_fast_q05_q50_q95_max": q(ref["ss"], [.05, .5, .95, 1]), "p_slow_fast_higher": hi("ss", sp["log_sd_ratio_slow_fast"]),
            "log_sd_ratio_intermediate_fast_q05_q50_q95_max": q(ref["si"], [.05, .5, .95, 1]), "p_intermediate_fast_higher": hi("si", sp["log_sd_ratio_intermediate_fast"]),
            "log_sd_ratio_ventilator_fast_q05_q50_q95_max": q(ref["sv"], [.05, .5, .95, 1]), "p_ventilator_fast_higher": hi("sv", sp["log_sd_ratio_ventilator_fast"]),
            "log_mad_ratio_slow_fast_q05_q50_q95_max": q(ref["sm"], [.05, .5, .95, 1]), "p_mad_slow_fast_higher": hi("sm", sp["log_mad_ratio_slow_fast"]),
            "excess_kurtosis_q05_q50_q95_max": q(ref["ku"], [.05, .5, .95, 1]), "p_kurtosis_higher": hi("ku", sp["excess_kurtosis"])}
    res[tag] = e
    return E, T, D, pos, neg, sc


if __name__ == "__main__":
    out = f"{cm.OUT}/gtex"; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(cm.SEED + 21)
    G = pd.read_csv(f"{GT}/genes.csv").set_index("symbol"); pc = [c for c in G.columns if c.startswith("pass_")]
    g = pd.read_csv(f"{cm.OUT}/programs/gene_correlation_with_response.csv.gz", index_col=0); g = g[(g.n_subclasses >= 15) & ~g.index.isin(list(cm.SEXG))]
    inG = g.index.intersection(G.index); pool_all = g.loc[inG][G.loc[inG, pc].all(axis=1).values]
    pool_cort = g.loc[inG][G.loc[inG, ["pass_" + t for t in CORT]].all(axis=1).values]
    res = {"sea_ad_genes_with_15_subclasses": int(len(g)), "matched_by_symbol": int(len(inG)), "universe_all_tissues": int(len(pool_all)), "universe_cortical": int(len(pool_cort))}
    top = g.sort_values("mean_r"); res["of_unrestricted_top_100_in_universe"] = {"positive": int(top.index[-100:].isin(pool_all.index).sum()), "negative": int(top.index[:100].isin(pool_all.index).sum())}
    S = pd.read_csv(f"{GT}/samples.csv"); res["non_mitochondrial_share_of_tpm_min_median_max"] = [float(x) for x in (S.nonmt_tpm / 1e6).quantile([0, .5, 1])]
    all13 = list(TISSUES); genes = np.array(pool_all.index)
    # ---- primary: all 13 tissues, 100 genes per side
    E, T, D, pos, neg, sc = run(all13, (), 100, rng, "primary_all_tissues", pool_all, res)
    pd.DataFrame({"gene": np.concatenate([genes[pos], genes[neg]]), "side": ["positive"] * len(pos) + ["negative"] * len(neg),
                  "sea_ad_mean_r": np.concatenate([pool_all.mean_r.values[pos], pool_all.mean_r.values[neg]])}).to_csv(f"{out}/gtex_signature.csv", index=False)
    D.to_csv(f"{out}/gtex_donor_scores.csv"); print(json.dumps(res["primary_all_tissues"], indent=1), flush=True)
    # correlation of the score between tissues; same-donor pairs that share no batch
    zt = pd.DataFrame({"donor": T.donor.values, "tissue": T.tissue.values, "z": tissue_z(sc, T.tissue), "bi": T.batch_isolation.values, "be": T.batch_expression.values})
    C = zt.pivot_table(index="donor", columns="tissue", values="z").corr(min_periods=30); C.round(3).to_csv(f"{out}/gtex_tissue_score_correlation.csv"); iu = np.triu_indices(len(C), 1)
    pr = zt.merge(zt, on="donor"); pr = pr[pr.tissue_x < pr.tissue_y]; nb = pr[(pr.bi_x != pr.bi_y) & (pr.be_x != pr.be_y)]; sb = pr[(pr.bi_x == pr.bi_y) | (pr.be_x == pr.be_y)]
    res["between_tissues"] = {"pair_correlation_median_min_max": [float(np.nanmedian(C.values[iu])), float(np.nanmin(C.values[iu])), float(np.nanmax(C.values[iu]))],
        "cortex_vs_frontal_cortex": float(C.at["brain_cortex", "brain_frontal_cortex_ba9"]), "cerebellum_vs_cerebellar_hemisphere": float(C.at["brain_cerebellum", "brain_cerebellar_hemisphere"]),
        "same_donor_pairs_all": [int(len(pr)), float(np.corrcoef(pr.z_x, pr.z_y)[0, 1])], "same_donor_pairs_no_shared_batch": [int(len(nb)), float(np.corrcoef(nb.z_x, nb.z_y)[0, 1])],
        "same_donor_pairs_shared_batch": [int(len(sb)), float(np.corrcoef(sb.z_x, sb.z_y)[0, 1])]}
    # ---- single genes (all GTEx genes; donor mean over tissues)
    res["single_genes"] = {}
    sg = [k for k in SINGLE if k in G.index and G.loc[k, pc].all()]; Es, Ts = load(all13, sg)
    for j, k in enumerate(sg):
        st, _ = donor_stats(Es[:, j], Ts, rng, nperm=5000)
        res["single_genes"][k] = {"sea_ad_mean_r": float(g.mean_r.get(k, np.nan)), "icc": st["icc"], "slow_vs_fast": st["slow_vs_fast"], "ventilator_vs_fast": st["ventilator_vs_fast"],
                                  "log_sd_ratio_slow_fast": st["spread"]["log_sd_ratio_slow_fast"], "log_sd_ratio_intermediate_fast": st["spread"]["log_sd_ratio_intermediate_fast"]}
    # ---- sensitivity
    for nside in (50, 200): run(all13, (), nside, rng, f"all_tissues_{nside}_per_side", pool_all, res, full=False)
    run(all13, ("center",), 100, rng, "all_tissues_plus_site", pool_all, res, full=False)
    run(all13, ("class",), 100, rng, "all_tissues_plus_cell_class_markers", pool_all, res, full=False)
    run(all13, ("center", "class"), 100, rng, "all_tissues_plus_site_and_markers", pool_all, res, full=False)
    run(all13, (), 100, rng, "all_tissues_sample_centred", pool_all, res, full=False, norm="centre")
    run(all13, (), 100, rng, "as_planned_tpm", pool_all, res, norm="tpm")
    Ec, Tc, Dc, posc, negc, _ = run(CORT, (), 100, rng, "cortical_tissues", pool_cort, res)
    # ---- gene-wise concordance in cortical tissues (donor means)
    gc = np.array(pool_cort.index); M = pd.DataFrame(Ec, index=Tc.donor.values).groupby(level=0).mean(); hd = Tc.drop_duplicates("donor").set_index("donor").hardy.reindex(M.index)
    grp = {"slow": np.where(hd.values == 4)[0], "fast": np.where(np.isin(hd.values, [1, 2]))[0], "ventilator": np.where(hd.values == 0)[0], "intermediate": np.where(hd.values == 3)[0]}
    mr = pool_cort.mean_r.values; rk = pd.Series(mr).rank().values; dd = {k: gene_d(M.values, grp[k], grp["fast"]) for k in ("slow", "ventilator", "intermediate")}
    conc = {"n_genes": int(len(gc)), "donors": {k: int(len(v)) for k, v in grp.items()}}
    for k in ("slow", "ventilator"):
        obs = float(np.corrcoef(pd.Series(dd[k]).rank().values, rk)[0, 1]); both = np.concatenate([grp[k], grp["fast"]]); na = len(grp[k]); null = []
        for _ in range(1000):
            p = rng.permutation(both); null.append(np.corrcoef(pd.Series(gene_d(M.values, p[:na], p[na:])).rank().values, rk)[0, 1])
        conc[f"spearman_{k}_vs_fast"] = obs; conc[f"null_abs_q95_{k}"] = float(np.quantile(np.abs(null), .95)); conc[f"p_perm_{k}"] = cm.emp_p(obs, null)
        conc[f"share_of_genes_abs_d_above_0.3_{k}"] = float((np.abs(dd[k]) > 0.3).mean())
    conc["spearman_between_slow_and_ventilator_effects"] = float(pd.Series(dd["slow"]).corr(pd.Series(dd["ventilator"]), method="spearman"))
    res["gene_wise_concordance_cortical"] = conc
    pd.DataFrame({"gene": gc, "sea_ad_mean_r": mr, "d_slow_vs_fast": dd["slow"], "d_ventilator_vs_fast": dd["ventilator"], "d_intermediate_vs_fast": dd["intermediate"]}).to_csv(f"{out}/gtex_gene_death_class.csv", index=False)
    # ---- genes that move with the two cold-inducible genes across donors (added after the first run; used by gtex_reverse.py)
    def anchor_r(Mx, tissues, cols):
        Ea, Ta = load(tissues, ["CIRBP", "RBM3"]); a = pd.DataFrame(Ea, index=Ta.donor.values, columns=["CIRBP", "RBM3"]).groupby(level=0).mean().reindex(Mx.index)[cols].mean(1)
        return cm.zs(Mx.values).T @ ((a.values - a.mean()) / a.std(ddof=1)) / (len(a) - 1)
    rc = anchor_r(M, CORT, ["CIRBP", "RBM3"]); Mall = pd.DataFrame(E, index=T.donor.values, columns=genes).groupby(level=0).mean()
    CS = pd.DataFrame({"gene": gc, "sea_ad_mean_r": mr, "r_with_cold_shock_anchor": rc, "r_with_cirbp": anchor_r(M, CORT, ["CIRBP"]), "r_with_rbm3": anchor_r(M, CORT, ["RBM3"])})
    CS["r_with_anchor_all_tissues"] = pd.Series(anchor_r(Mall, all13, ["CIRBP", "RBM3"]), index=genes).reindex(gc).values
    CS.to_csv(f"{out}/gtex_gene_cold_shock.csv", index=False)
    res["cold_shock_anchor"] = {"genes": ["CIRBP", "RBM3"], "donors": int(len(M)), "tissues": CORT, "spearman_of_gene_correlations_with_sea_ad_mean_r": float(pd.Series(rc).corr(pd.Series(mr), method="spearman")),
                                "share_of_genes_abs_r_above_0.3": float((np.abs(rc) > 0.3).mean())}
    # ---- leading donor-level components of GTEx brain expression (added after the first run)
    Md = pd.DataFrame(E, index=T.donor.values).groupby(level=0).mean(); nt = T.groupby("donor").size().reindex(Md.index); Md = Md[nt >= 4]
    X = Md.values - Md.values.mean(0); U, Sv, Vt = np.linalg.svd(X, full_matrices=False); ve = Sv ** 2 / (Sv ** 2).sum()
    hd = T.drop_duplicates("donor").set_index("donor").reindex(Md.index); rows = []; mra = pool_all.mean_r.values; fastm = np.isin(hd.hardy.values, [1, 2])
    for k in range(8):
        pcs = U[:, k] * Sv[k]; proj = E @ Vt[k]; cnt = T.groupby("donor").size(); kk = T.donor.isin(cnt[cnt >= 2].index).values
        rows.append({"component": k + 1, "variance_share": float(ve[k]), "loading_spearman_with_sea_ad_mean_r": float(pd.Series(Vt[k]).corr(pd.Series(mra), method="spearman")),
                     "sample_icc": float(cm.icc_unbalanced(tissue_z(proj, T.tissue)[kk][:, None], pd.factorize(T.donor[kk])[0])[0]),
                     "d_slow_vs_fast": cohen_d(pcs[hd.hardy.values == 4], pcs[fastm]), "d_ventilator_vs_fast": cohen_d(pcs[hd.hardy.values == 0], pcs[fastm]),
                     "r_age": float(np.corrcoef(pcs, hd.age)[0, 1]), "r_female": float(np.corrcoef(pcs, hd.female)[0, 1]),
                     "r_with_signature_score": float(np.corrcoef(pcs, D.score.reindex(Md.index))[0, 1])})
    PCt = pd.DataFrame(rows); PCt.to_csv(f"{out}/gtex_donor_components.csv", index=False)
    res["donor_components"] = {"n_donors": int(len(Md)), "table": PCt.round(3).to_dict(orient="records"),
                               "share_of_signature_score_variance_in_first_8": float(sum(r["r_with_signature_score"] ** 2 for r in rows))}
    json.dump(res, open(f"{out}/gtex_axis.json", "w"), indent=1)
    for k, e in res.items():
        if not isinstance(e, dict) or "icc" not in e: continue
        print(f"{k:38s} n {e['donors']:3d} coh {e['coherence_planned']:+.2f} var {e['score_variance']:.3f} icc {e['icc']:.2f} | slow-fast d {e['slow_vs_fast']['d']:+.2f} (p {e['slow_vs_fast'].get('p_perm', float('nan')):.4f}) "
              f"trend {e['trend_fast_intermediate_slow']['rho']:+.2f} (p {e['trend_fast_intermediate_slow'].get('p_perm', float('nan')):.4f}) vent-fast d {e['ventilator_vs_fast']['d']:+.2f} (p {e['ventilator_vs_fast'].get('p_perm', float('nan')):.4f})")
    for k in ("primary_all_tissues", "as_planned_tpm", "cortical_tissues"): print(k, json.dumps(res[k]["spread"]), json.dumps(res[k]["random_signatures"], indent=1))
    print(json.dumps({k: res[k] for k in ("between_tissues", "single_genes", "gene_wise_concordance_cortical")}, indent=1))
    print(PCt.round(3).to_string())
