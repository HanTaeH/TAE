"""Temperature signatures from experiments, compared with the person-level axis (TEMPERATURE_PLAN.md; exploratory).

Question: do the genes that respond to temperature in experiments lie at the matching ends of the person-level
  axis, apart from the markers already used to name it, and do other stresses line up with the axis as well?
Method: for each contrast of temperature_contrasts.csv (temperature_design.py) the recount3 gene sums give a
  statistic d per gene (high minus low over a floored standard deviation). The 100 candidates with the largest
  and the 100 with the smallest d form the signature (strict version: without the genes of the axis signature
  and the temperature markers; full version: nothing removed). Readout A, gene level: mean axis loading of the
  up genes minus that of the down genes, with the loading taken from SEA-AD and from GTEx. Readout B, donor
  level in GTEx: score of the signature against the axis score, the CIRBP and RBM3 anchor and the manner of
  death. Both against random signed sets matched by decile of expression. Readout D: agreement of d between
  contrasts. The reading rules of the plan are evaluated at the end. Readout C (SEA-AD donors) is in
  temperature_seaad.py, which reads the signatures written here.
Inputs: P1_RECOUNT (cache of gene sums, annotation and the HGNC table; filled here), temperature/
  temperature_contrasts.csv, programs/gene_correlation_with_response.csv.gz, gtex/gtex_signature.csv, GTEx
  arrays (P1_GTEX).
Outputs: temperature/temperature.json, temperature_summary.csv, temperature_gene_d.csv.gz,
  temperature_signatures.csv, temperature_agreement.csv.
"""
import gzip, json, os, re
import numpy as np, pandas as pd
from scipy.stats import rankdata
import common as cm
import gtex_axis as ga
from programs import HSP
from fever_genes import FEVER
from recount_catalog import BASE, RC, fetch

ANN = {"human": "G026", "mouse": "M023"}
HGNC = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
NSIDE = 100; NR = 10000; NRD = 1000
COLD = ["CIRBP", "RBM3"]; HEAT = ["HSPA1A", "HSPA1B", "DNAJB1", "HSPH1"]
MARK = {"hypoxia": ["VEGFA", "BNIP3", "EGLN3", "ADM", "CA9"], "er_stress": ["HSPA5", "DDIT3", "HERPUD1", "SEL1L", "XBP1"],
        "glucocorticoid": ["FKBP5", "TSC22D3", "PER1", "KLF9"], "inflammation": ["NFKBIA", "TNFAIP3", "ICAM1", "NFKB2"]}
COMP = tuple(MARK); MILD = ("T1", "T2", "T3", "T4"); HEATSHOCK = ("H1", "H2", "H3", "H4")


def cached(path, url):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f: f.write(fetch(url))
    return path


def annotation(sp):
    """Gene table of the recount3 annotation: name, chromosome, span, MGI id (mouse)."""
    p = cached(f"{RC}/annot/{sp}.gene_sums.{ANN[sp]}.gtf.gz", f"{BASE}/{sp}/annotations/gene_sums/{sp}.gene_sums.{ANN[sp]}.gtf.gz"); rows = []
    with gzip.open(p, "rt") as f:
        for ln in f:
            if ln.startswith("#"): continue
            x = ln.rstrip("\n").split("\t")
            if x[2] != "gene": continue
            g = lambda k: (re.search(k + r' "([^"]+)"', x[8]) or [None, ""])[1]
            rows.append((g("gene_id"), g("gene_name"), x[0], int(x[4]) - int(x[3]) + 1, g("mgi_id")))
    return pd.DataFrame(rows, columns=["gene_id", "name", "chr", "span", "mgi"]).set_index("gene_id")


def human_symbol(sp, A):
    """Human gene symbol of every row of the annotation (mouse: one-to-one pairs through the MGI id)."""
    if sp == "human": return A.name
    h = pd.read_csv(cached(f"{RC}/orth/hgnc_complete_set.txt", HGNC), sep="\t", dtype=str, usecols=["symbol", "mgd_id"]).dropna()
    h = h[~h.mgd_id.str.contains("|", regex=False)]; h = h[~h.mgd_id.duplicated(keep=False) & ~h.symbol.duplicated(keep=False)]
    mg = A.mgi[A.mgi != ""]; mg = mg[~mg.duplicated(keep=False)]
    return mg.map(h.set_index("mgd_id").symbol).reindex(A.index)


def gene_sums(sp, study):
    p = cached(f"{RC}/gene_sums/sra.gene_sums.{study}.{ANN[sp]}.gz", f"{BASE}/{sp}/data_sources/sra/gene_sums/{study[-2:]}/{study}/sra.gene_sums.{study}.{ANN[sp]}.gz")
    return pd.read_csv(p, sep="\t", comment="#", index_col=0)


def contrast_d(S, d, A, hs):
    """Statistic d per human gene symbol for one contrast (rows d of the design table, gene sums S of the study)."""
    X = S[d.run.values].T.groupby(d.unit.values).sum(); U = d.drop_duplicates("unit").set_index("unit").reindex(X.index)
    nonmt = (A.chr.reindex(S.index) != "chrM").values
    V = np.log2(X.values / X.values[:, nonmt].sum(1, keepdims=True) * 1e6 + 1); keep = V.mean(0) >= 1
    Z = [np.ones(len(U)), (U.group == "high").values.astype(float)]
    if (U.block != "").any(): Z.append(pd.get_dummies(U.block, drop_first=True).values.astype(float))
    Z = np.column_stack(Z); beta = np.linalg.lstsq(Z, V, rcond=None)[0]; df = len(U) - np.linalg.matrix_rank(Z)
    s = np.sqrt(((V - Z @ beta) ** 2).sum(0) / df); s0 = np.median(s[keep]); dd = beta[1] / (s + s0)
    T = pd.DataFrame({"symbol": hs.reindex(S.index).values, "d": dd, "tot": X.values.sum(0)})[keep & nonmt]
    T = T[T.symbol.notna() & (T.symbol != "")].sort_values("tot").drop_duplicates("symbol", keep="last").set_index("symbol")
    return T.d, {"units_high": int((U.group == "high").sum()), "units_low": int((U.group == "low").sum()), "runs": int(len(d)), "blocks": int(U.block[U.block != ""].nunique()),
                 "residual_df": int(df), "genes_passing_filter": int(keep.sum()), "genes_with_human_symbol": int(len(T)), "s0": float(s0)}


def validity(cls, dser):
    """Marker check on all filtered genes of the experiment (plan: 'Check of each experiment')."""
    pct = dser.rank(pct=True); med = lambda gs: float(np.median([pct[x] for x in gs if x in pct.index])) if any(x in pct.index for x in gs) else None
    out = {"percentile_" + x: (float(pct[x]) if x in pct.index else None) for x in COLD}; out["percentile_heat_shock_median"] = med(HEAT)
    out["heat_shock_markers_measured"] = [x for x in HEAT if x in pct.index]
    if cls in COMP:
        out["percentile_class_markers_median"] = med(MARK[cls]); out["class_markers_measured"] = [x for x in MARK[cls] if x in pct.index]
        out["valid"] = bool(out["percentile_class_markers_median"] is not None and out["percentile_class_markers_median"] >= 0.95)
    else:
        cold = any(out["percentile_" + x] is not None and out["percentile_" + x] <= 0.05 for x in COLD)
        heat = out["percentile_heat_shock_median"] is not None and out["percentile_heat_shock_median"] >= 0.95
        out["valid"] = bool(cold or heat); out["valid_by"] = [k for k, v in (("cold_markers_low", cold), ("heat_shock_markers_high", heat)) if v]
    return out


def strata_draw(rng, strata, up, dn, nrep):
    """Random signed sets: in each stratum as many up and down genes as the signature has there (indices of candidates)."""
    U = []; D = []
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]; ku = int(up[idx].sum()); kd = int(dn[idx].sum())
        if ku + kd == 0: continue
        o = np.argsort(rng.random((nrep, len(idx))), axis=1)[:, :ku + kd]; U.append(idx[o[:, :ku]]); D.append(idx[o[:, ku:]])
    return np.hstack(U), np.hstack(D)


def against(obs, ref, n):
    c = ref.mean()
    return {"observed": float(obs), "random_mean": float(c), "random_sd": float(ref.std(ddof=1)), "z": float((obs - c) / ref.std(ddof=1)), "random_q05_q95": [float(x) for x in np.quantile(ref, [.05, .95])],
            "p_greater": float(((ref >= obs).sum() + 1) / (n + 1)), "p_less": float(((ref <= obs).sum() + 1) / (n + 1)), "p_two_sided": float(((np.abs(ref - c) >= abs(obs - c)).sum() + 1) / (n + 1))}


class Gtex:
    """GTEx brain arrays for the candidate pool: axis score per donor, anchor, loadings, donor-level scoring of gene sets."""

    def __init__(self, pool, sig):
        self.genes = np.array(pool.index); E, T = ga.load(list(ga.TISSUES), np.append(self.genes, "RBM3")); self.E = E[:, :-1]; self.T = T
        self.col = pd.Series(np.arange(len(self.genes)), index=self.genes); self.tis = [np.where(T.tissue.values == t)[0] for t in T.tissue.unique()]
        don, inv = np.unique(T.donor.values, return_inverse=True); DM = np.zeros((len(don), len(T))); DM[inv, np.arange(len(T))] = 1; self.DM = DM / DM.sum(1, keepdims=True); self.donors = don
        hardy = T.drop_duplicates("donor").set_index("donor").hardy.reindex(don).values; self.fast = np.isin(hardy, [1, 2]); self.slow = hardy == 4
        pos = self.col.reindex(sig.gene[sig.side == "positive"]).values; neg = self.col.reindex(sig.gene[sig.side == "negative"]).values
        self.axis = self.donor(ga.score(self.E, pos, neg)[:, None])[:, 0]; self.axis_rank = self.rk(self.axis[:, None])
        self.anchor = self.donor(((self.E[:, self.col["CIRBP"]] + E[:, -1]) / 2)[:, None])[:, 0]; self.anchor_rank = self.rk(self.anchor[:, None])
        M = self.DM @ self.E; a = (self.axis - self.axis.mean()) / self.axis.std(ddof=1)   # donor means of the standardized residuals, as in fever_genes.py
        self.loading = pd.Series(cm.zs(M).T @ a / (len(a) - 1), index=self.genes)

    def donor(self, S):
        Z = np.empty_like(S, dtype=float)
        for idx in self.tis: x = S[idx]; Z[idx] = (x - x.mean(0)) / x.std(0, ddof=1)
        return self.DM @ Z

    @staticmethod
    def rk(D):
        R = rankdata(D, axis=0); R = R - R.mean(0); return R / np.linalg.norm(R, axis=0)

    def readout(self, ci, up, dn, U, D):
        """Donor-level statistics of a signature (candidate columns ci, boolean up and dn) and of the random sets U, D."""
        Ec = self.E[:, ci]; W = np.zeros((len(ci), 1 + len(U))); W[up, 0] = 1 / up.sum(); W[dn, 0] = -1 / dn.sum(); j = np.arange(len(U))[:, None] + 1
        W[U, j] = 1 / U.shape[1]; W[D, j] = -1 / D.shape[1]; Dn = self.donor(Ec @ W); R = self.rk(Dn)
        ra = (self.axis_rank.T @ R)[0]; rc = (self.anchor_rank.T @ R)[0]; sd = Dn[self.slow].std(0, ddof=1) / Dn[self.fast].std(0, ddof=1); n = len(U)
        return {"spearman_with_axis_score": against(ra[0], ra[1:], n), "spearman_with_cirbp_rbm3_anchor": against(rc[0], rc[1:], n), "sd_ratio_slow_to_fast": against(sd[0], sd[1:], n)}, Dn[:, 0]


def signature(dser, cand, nside):
    o = dser.reindex(cand).sort_values(); up = np.isin(cand, o.index[-nside:]); dn = np.isin(cand, o.index[:nside]); return up, dn


def gene_level(rng, dser, cand, nside, strata, LS, LG, nrep=NR):
    up, dn = signature(dser, cand, nside); U, D = strata_draw(rng, strata, up, dn, nrep); out = {}
    for nm, L in (("sea_ad", LS), ("gtex", LG)):
        v = L.reindex(cand).values; out[f"delta_{nm}"] = against(v[up].mean() - v[dn].mean(), v[U].mean(1) - v[D].mean(1), nrep)
        out[f"spearman_d_with_loading_{nm}"] = float(pd.Series(dser.reindex(cand).values).corr(pd.Series(v), method="spearman"))
    return out, up, dn, U, D


def rule(res, ids, version):
    """Rules 2 and 3 of the plan for the contrasts `ids` in one version."""
    val = [c for c in ids if res[c]["check"]["valid"]]; e = {"valid": val, "not_valid": [c for c in ids if c not in val]}
    g = lambda c, k: res[c][version]["gene_level"][k]
    pos = [c for c in val if all(g(c, k)["observed"] > 0 and g(c, k)["p_greater"] < 0.05 for k in ("delta_sea_ad", "delta_gtex"))]
    neg = [c for c in val if any(g(c, k)["observed"] < 0 and g(c, k)["p_two_sided"] < 0.05 for k in ("delta_sea_ad", "delta_gtex"))]
    e["positive_in_both_loadings"] = pos; e["significantly_negative_in_a_loading"] = neg
    e["rule_2_met"] = bool(len(pos) >= 2 and len(pos) > len(val) / 2 and not neg); e["opposite_directions"] = bool(pos and neg)
    e["median_delta"] = {k: (float(np.median([g(c, k)["observed"] for c in val])) if val else None) for k in ("delta_sea_ad", "delta_gtex")}
    e["comparison_classes_median_abs_delta"] = {}; larger = set()
    for cl in COMP:
        cs = [c for c in res if res[c]["class"] == cl and not c[-1].isalpha() and res[c]["check"]["valid"]]
        m = {k: (float(np.median([abs(g(c, k)["observed"]) for c in cs])) if cs else None) for k in ("delta_sea_ad", "delta_gtex")}
        e["comparison_classes_median_abs_delta"][cl] = {"valid_contrasts": cs, **m}
        if val and cs and any(m[k] >= e["median_delta"][k] for k in m): larger.add(cl)
    e["classes_equal_or_larger"] = sorted(larger); e["rule_3_met"] = bool(val and not larger)
    return e


if __name__ == "__main__":
    out = f"{cm.OUT}/temperature"; rng = np.random.default_rng(cm.SEED + 27)
    # candidate pool and axis signature of the GTEx analysis (gtex_axis.py)
    G = pd.read_csv(f"{ga.GT}/genes.csv").set_index("symbol"); pc = [c for c in G.columns if c.startswith("pass_")]
    g = pd.read_csv(f"{cm.OUT}/programs/gene_correlation_with_response.csv.gz", index_col=0); g = g[(g.n_subclasses >= 15) & ~g.index.isin(list(cm.SEXG))]
    inG = g.index.intersection(G.index); pool = g.loc[inG][G.loc[inG, pc].all(axis=1).values]; sig = pd.read_csv(f"{cm.OUT}/gtex/gtex_signature.csv")
    assert sig.gene.isin(pool.index).all() and len(sig) == 200
    X = Gtex(pool, sig); old = pd.read_csv(f"{cm.OUT}/gtex/gtex_donor_scores.csv", index_col=0).score.reindex(X.donors).values
    assert np.allclose(old, X.axis, atol=1e-8), "axis score differs from gtex_axis.py"
    LS = pool.mean_r; LG = X.loading; excl = set(sig.gene) | set(COLD) | set(HSP) | set(FEVER)
    res = {"pool_genes": int(len(pool)), "removed_in_strict_version": int(len(excl & set(pool.index))), "gtex_donors": int(len(X.donors)),
           "loadings_spearman_sea_ad_with_gtex": float(LS.corr(LG, method="spearman")),
           "loadings_spearman_sea_ad_with_gtex_without_removed": float(LS.drop(list(excl), errors="ignore").corr(LG, method="spearman")),
           "axis_score_spearman_with_anchor": float(pd.Series(X.axis).corr(pd.Series(X.anchor), method="spearman")),
           "axis_score_sd_ratio_slow_to_fast": float(X.axis[X.slow].std(ddof=1) / X.axis[X.fast].std(ddof=1))}
    lexp = np.log2(G.mean_tpm.reindex(pool.index) + 1); span = annotation("human"); span = span[~span.name.duplicated(keep=False)].set_index("name").span.reindex(pool.index)
    res["pool_genes_with_span"] = int(span.notna().sum())
    C = pd.read_csv(f"{out}/temperature_contrasts.csv", dtype=str).fillna(""); ann = {}; sums = {}; dall = {}; sets = []; scores = {}; con = {}
    for cid, d in C.groupby("contrast", sort=False):
        sp, study, cls = d.species.iloc[0], d.study.iloc[0], d["class"].iloc[0]
        if sp not in ann: A = annotation(sp); ann[sp] = (A, human_symbol(sp, A))
        if study not in sums: sums[study] = gene_sums(sp, study)
        dser, info = contrast_d(sums[study], d, *ann[sp]); dall[cid] = dser
        e = {"class": cls, "species": sp, "study": study, "description": d.description.iloc[0], **info, "check": validity(cls, dser)}
        for ver in ("strict", "full"):
            cand = np.array([x for x in pool.index if x in dser.index and not (ver == "strict" and x in excl)]); st = pd.qcut(lexp[cand].values, 10, labels=False)
            gl, up, dn, U, D = gene_level(rng, dser, cand, NSIDE, st, LS, LG); ci = X.col[cand].values
            dl, sc = X.readout(ci, up, dn, U[:NRD], D[:NRD]); e[ver] = {"candidates": int(len(cand)), "gene_level": gl, "gtex_donor_level": dl}
            scores[f"{cid}_{ver}"] = sc
            sets += [(cid, ver, "up", x) for x in cand[up]] + [(cid, ver, "down", x) for x in cand[dn]]
            if ver == "strict":   # variants of the gene-level readout
                for ns in (50, 200): e[ver][f"gene_level_{ns}_per_side"] = gene_level(rng, dser, cand, ns, st, LS, LG)[0]
                ok = span[cand].notna().values; c2 = cand[ok]; st2 = pd.qcut(lexp[c2].values, 10, labels=False) * 10 + pd.qcut(np.log10(span[c2].values), 10, labels=False)
                e[ver]["gene_level_matched_also_by_gene_length"] = {"candidates": int(len(c2)), **gene_level(rng, dser, c2, NSIDE, st2, LS, LG)[0]}
        con[cid] = e
        print(cid, cls, study, info["units_high"], info["units_low"], "valid", e["check"]["valid"], {k: round(v, 3) if v is not None else None for k, v in e["check"].items() if k.startswith("percentile")},
              "| strict delta sea-ad %.3f (p %.4f) gtex %.3f (p %.4f) | r axis %.2f" % (e["strict"]["gene_level"]["delta_sea_ad"]["observed"], e["strict"]["gene_level"]["delta_sea_ad"]["p_greater"],
              e["strict"]["gene_level"]["delta_gtex"]["observed"], e["strict"]["gene_level"]["delta_gtex"]["p_greater"], e["strict"]["gtex_donor_level"]["spearman_with_axis_score"]["observed"]), flush=True)
    res["contrasts"] = con
    # D: agreement of d between contrasts over the shared candidates (strict removals)
    Dm = pd.DataFrame(dall); Dm.index.name = "gene"; Dm.round(4).to_csv(f"{out}/temperature_gene_d.csv.gz")
    Ag = Dm.reindex([x for x in pool.index if x not in excl]).corr(method="spearman", min_periods=500); Ag.round(3).to_csv(f"{out}/temperature_agreement.csv")
    pd.DataFrame(sets, columns=["contrast", "version", "side", "gene"]).to_csv(f"{out}/temperature_signatures.csv", index=False)
    pd.DataFrame(scores, index=X.donors).assign(axis=X.axis, cirbp_rbm3_anchor=X.anchor).round(4).to_csv(f"{out}/temperature_gtex_donor_scores.csv")
    main = [c for c in con if not c[-1].isalpha()]
    res["agreement_between_contrasts"] = {"mild_pairs_T1_T4": {f"{a}_{b}": float(Ag.loc[a, b]) for i, a in enumerate(MILD) for b in MILD[i + 1:]},
                                          "heat_shock_pairs_H1_H4": {f"{a}_{b}": float(Ag.loc[a, b]) for i, a in enumerate(HEATSHOCK) for b in HEATSHOCK[i + 1:]},
                                          "median_mild_with_heat_shock": float(np.median([Ag.loc[a, b] for a in MILD for b in HEATSHOCK])),
                                          "median_mild_with_comparison": float(np.median([Ag.loc[a, b] for a in MILD for b in main if con[b]["class"] in COMP]))}
    res["rules"] = {f"{nm}_{ver}": rule(con, ids, ver) for nm, ids in (("mild_range", MILD), ("heat_shock", HEATSHOCK)) for ver in ("strict", "full")}
    rows = []
    for cid, e in con.items():
        for ver in ("strict", "full"):
            gl = e[ver]["gene_level"]; dl = e[ver]["gtex_donor_level"]; ck = e["check"]
            rows.append({"contrast": cid, "class": e["class"], "study": e["study"], "version": ver, "units_high": e["units_high"], "units_low": e["units_low"], "valid": ck["valid"],
                         "pct_CIRBP": ck["percentile_CIRBP"], "pct_RBM3": ck["percentile_RBM3"], "pct_heat_shock": ck["percentile_heat_shock_median"], "pct_class_markers": ck.get("percentile_class_markers_median"),
                         "candidates": e[ver]["candidates"], "delta_sea_ad": gl["delta_sea_ad"]["observed"], "z_sea_ad": gl["delta_sea_ad"]["z"], "p_greater_sea_ad": gl["delta_sea_ad"]["p_greater"], "p_two_sided_sea_ad": gl["delta_sea_ad"]["p_two_sided"],
                         "delta_gtex": gl["delta_gtex"]["observed"], "z_gtex": gl["delta_gtex"]["z"], "p_greater_gtex": gl["delta_gtex"]["p_greater"], "p_two_sided_gtex": gl["delta_gtex"]["p_two_sided"],
                         "spearman_d_loading_sea_ad": gl["spearman_d_with_loading_sea_ad"], "spearman_d_loading_gtex": gl["spearman_d_with_loading_gtex"],
                         "r_axis": dl["spearman_with_axis_score"]["observed"], "r_axis_random_q95": dl["spearman_with_axis_score"]["random_q05_q95"][1], "p_greater_r_axis": dl["spearman_with_axis_score"]["p_greater"],
                         "p_two_sided_r_axis": dl["spearman_with_axis_score"]["p_two_sided"], "r_anchor": dl["spearman_with_cirbp_rbm3_anchor"]["observed"], "p_less_r_anchor": dl["spearman_with_cirbp_rbm3_anchor"]["p_less"],
                         "sd_ratio_slow_fast": dl["sd_ratio_slow_to_fast"]["observed"], "p_greater_sd_ratio": dl["sd_ratio_slow_to_fast"]["p_greater"]})
    S = pd.DataFrame(rows); S.to_csv(f"{out}/temperature_summary.csv", index=False)
    json.dump(res, open(f"{out}/temperature.json", "w"), indent=1)
    print(S[S.version == "strict"].drop(columns=["study", "version", "p_two_sided_sea_ad", "p_two_sided_gtex", "candidates"]).round(3).to_string())
    print(json.dumps({k: v for k, v in res.items() if k != "contrasts"}, indent=1))
