"""Signatures of the experiments scored in SEA-AD donors (TEMPERATURE_PLAN.md, readout C; exploratory).

Question: does a signature defined by an experiment (temperature or another stress) follow the response R across
  SEA-AD donors, and does it carry the association of R with dementia?
Method: as in gtex_reverse.py. Deviation of every pool gene per subclass (within-region residual on the
  covariates of the response); score of a sample = mean of the up genes minus mean of the down genes; donor
  value = mean over the core regions, then over the subclasses (donors with a value in at least half of the
  subclasses). Statistics: Spearman correlation with R; partial correlation of the score with dementia for each
  covariate set; the association of R with dementia after adding the score. Reference: 300 random signed sets
  of 100 genes per side from the pool, scored in the same way. The axis signature of the GTEx analysis is
  scored as a positive control of the method.
Inputs: aggregated counts, main response run, temperature/temperature_signatures.csv, gtex/gtex_signature.csv.
Outputs: temperature/temperature_seaad.json, temperature_seaad.csv, temperature_seaad_donor.csv.
"""
import sys, json
import numpy as np, pandas as pd
import common as cm
import gtex_axis as ga
from response import DEV_COV, deviation
from systemic_state import fl

NSIDE = 100; NRAND = 300; MINSIDE = 30

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/temperature"; rng = np.random.default_rng(cm.SEED + 28)
    # the candidate pool of temperature_signatures.py
    G = pd.read_csv(f"{ga.GT}/genes.csv").set_index("symbol"); pc = [c for c in G.columns if c.startswith("pass_")]
    g0 = pd.read_csv(f"{cm.OUT}/programs/gene_correlation_with_response.csv.gz", index_col=0); g0 = g0[(g0.n_subclasses >= 15) & ~g0.index.isin(list(cm.SEXG))]
    inG = g0.index.intersection(G.index); universe = np.array(g0.loc[inG][G.loc[inG, pc].all(axis=1).values].index)
    S = pd.read_csv(f"{out}/temperature_signatures.csv"); sets = {}
    for (cid, ver), d in S.groupby(["contrast", "version"], sort=False): sets[f"{cid}_{ver}"] = (list(d.gene[d.side == "up"]), list(d.gene[d.side == "down"]))
    sg = pd.read_csv(f"{cm.OUT}/gtex/gtex_signature.csv"); sets["axis_signature"] = (list(sg.gene[sg.side == "positive"]), list(sg.gene[sg.side == "negative"]))
    rand = [rng.choice(universe, 2 * NSIDE, replace=False) for _ in range(NRAND)]
    don = cm.load_donors(); subs = cm.primary_subclasses(); donors = np.array(sorted(don.index))
    R = pd.read_csv(f"{cm.OUT}/{tag}/donor_response.csv", index_col=0)["R"].reindex(donors)
    per = {k: [] for k in sets}; nused = {k: [] for k in sets}; rnum = np.zeros((len(donors), NRAND)); rden = np.zeros((len(donors), NRAND))
    col = pd.Series(np.arange(len(universe)), index=universe)
    for c in subs:
        L, g, genes = cm.load_subclass(c); V0 = cm.region_resid(L, g, []); core = np.isin(g.region.values, cm.CORE) & ~np.isnan(V0[:, 0])
        gi = pd.Series(np.arange(len(genes)), index=genes); ui = gi.reindex(universe); present = ui.notna().values
        D = np.full((len(g), len(universe)), np.nan); D[:, present] = deviation(V0[:, ui[present].astype(int).values], g, DEV_COV)
        def sc(pos, neg):
            a = col.reindex(pos).values; b = col.reindex(neg).values; a = a[present[a]]; b = b[present[b]]
            if min(len(a), len(b)) < MINSIDE: return None, 0
            return np.nanmean(D[:, a], 1) - np.nanmean(D[:, b], 1), min(len(a), len(b))
        for k, (pos, neg) in sets.items():
            v, n = sc(pos, neg)
            if v is None: continue
            nused[k].append(n); okv = core & ~np.isnan(v); per[k].append(pd.Series(v[okv], index=g.donor.values[okv]).groupby(level=0).mean().rename(c))
        for j, pick in enumerate(rand):
            v, n = sc(pick[:NSIDE], pick[NSIDE:])
            if v is None: continue
            okv = core & ~np.isnan(v); s = pd.Series(v[okv], index=g.donor.values[okv]).groupby(level=0).mean().reindex(donors)
            rnum[:, j] += s.fillna(0).values; rden[:, j] += s.notna().values
        print(c, flush=True)
    Rnd = rnum / np.where(rden < 0.5 * len(subs), np.nan, rden)
    rr = np.array([pd.Series(Rnd[:, j]).corr(pd.Series(R.values), method="spearman") for j in range(NRAND)])
    rdem = {nm: [] for nm in cm.COVSETS}; rmed = {nm: [] for nm in cm.COVSETS}
    for j in range(NRAND):
        v = pd.Series(Rnd[:, j], index=donors, name="s")
        for nm, cv in cm.COVSETS.items():
            d = pd.concat([v, R.rename("R"), don[["dementia"] + cv]], axis=1).dropna()
            rdem[nm].append(cm.partial_spearman(d.s.values, d.dementia.values, d[cv].values)); rmed[nm].append(cm.partial_spearman(d.R.values, d.dementia.values, d[cv + ["s"]].values))
    rdem = {k: np.array(v) for k, v in rdem.items()}; rmed = {k: np.array(v) for k, v in rmed.items()}
    res = {"donors_with_response": int(R.notna().sum()), "subclasses": len(subs), "pool_genes": int(len(universe)),
           "random_signed_sets": {"n": NRAND, "spearman_with_response_q05_q50_q95": [float(x) for x in np.quantile(rr, [.05, .5, .95])], "abs_spearman_with_response_q95_max": [float(np.quantile(np.abs(rr), .95)), float(np.abs(rr).max())],
                                  **{f"abs_score_dementia_{nm}_q95": float(np.quantile(np.abs(rdem[nm]), .95)) for nm in cm.COVSETS},
                                  **{f"response_dementia_{nm}_plus_score_q05_q50": [float(x) for x in np.quantile(rmed[nm], [.05, .5])] for nm in cm.COVSETS}}}
    cons = {}; rows = []
    for k in sets:
        P = pd.concat(per[k], axis=1); v = P.mean(1)[P.notna().sum(1) >= 0.5 * P.shape[1]].rename(k).reindex(donors); cons[k] = v
        r = float(pd.concat([v, R], axis=1).dropna().corr(method="spearman").iloc[0, 1])
        e = {"n_subclasses": int(P.shape[1]), "genes_per_side_used_median": float(np.median(nused[k])), "spearman_with_R": r,
             "p_greater_within_random": float(((rr >= r).sum() + 1) / (NRAND + 1)), "p_abs_within_random": float(((np.abs(rr) >= abs(r)).sum() + 1) / (NRAND + 1))}
        for nm, cv in cm.COVSETS.items():
            d = pd.concat([v, R.rename("R"), don[["dementia"] + cv]], axis=1).dropna()
            e[f"score_dementia_{nm}"] = float(cm.partial_spearman(d[k].values, d.dementia.values, d[cv].values)); e[f"score_dementia_{nm}_p_within_random"] = cm.emp_p(e[f"score_dementia_{nm}"], rdem[nm])
            e[f"response_dementia_{nm}"] = float(cm.partial_spearman(d.R.values, d.dementia.values, d[cv].values))
            e[f"response_dementia_{nm}_plus_score"] = float(cm.partial_spearman(d.R.values, d.dementia.values, d[cv + [k]].values))
            e[f"response_dementia_{nm}_plus_score_p_lower_within_random"] = float(((rmed[nm] <= e[f"response_dementia_{nm}_plus_score"]).sum() + 1) / (NRAND + 1))
            e[f"score_dementia_{nm}_plus_response"] = float(cm.partial_spearman(d[k].values, d.dementia.values, d[cv + ["R"]].values)); e[f"n_{nm}"] = int(len(d))
        d = pd.concat([v, don[["dementia"] + cm.COVSETS["A"]]], axis=1).dropna(); e["score_dementia_A_permutation"] = fl(d[k].values, d.dementia.values, d[cm.COVSETS["A"]].values)
        res[k] = e; rows.append({"set": k, **{a: b for a, b in e.items() if not isinstance(b, dict)}, "score_dementia_A_permutation_p": e["score_dementia_A_permutation"]["p"]})
    C = pd.DataFrame(cons); C.join(R.rename("R")).round(5).to_csv(f"{out}/temperature_seaad_donor.csv")
    T = pd.DataFrame(rows); T.to_csv(f"{out}/temperature_seaad.csv", index=False)
    json.dump(res, open(f"{out}/temperature_seaad.json", "w"), indent=1)
    print(T[["set", "n_subclasses", "genes_per_side_used_median", "spearman_with_R", "p_greater_within_random", "score_dementia_A", "score_dementia_A_p_within_random", "response_dementia_A", "response_dementia_A_plus_score"]].round(3).to_string())
    print(json.dumps(res["random_signed_sets"], indent=1))
