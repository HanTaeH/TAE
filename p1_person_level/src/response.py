"""Pathology-adjusted response score (plan sections 4.2-4.4, 5.2, 5.3).

Question: does a cross-fitted disease-direction score, after adjustment for pathology, agree across regions
  and cell types within a person and go with dementia, more than arbitrary directions do?
Method: five donor folds; gene weights = mean product of region-standardized expression and region-
  standardized local pathology in training donors; top genes kept; held-out samples scored; within-region
  residual on CPS_Global, age, sex, PMI and genes detected = deviation D; donor consensus R = mean of D over
  CORE regions and primary subclasses. Nulls: matched random gene sets carrying the real weights (1a:
  expression decile; 1b: also person-share quintile), one random gene set with one weight vector shared by
  all subclasses (1c, for agreement across cell types) and directions learned on pathology profiles permuted
  among donors (2). Statistics: partial Spearman of R with dementia given covariate sets A, B, C
  (Freedman-Lane p, donor bootstrap interval, null p), pairwise agreement of D by type of cell pair.
Inputs: aggregated counts (P1_AGG), CPS file, quantitative neuropathology (see common.py).
"""
import os, sys, json, time, itertools
import numpy as np, pandas as pd
import common as cm

DEV_COV = ["cps_global", "age", "female", "PMI", "ngenes"]
TECH = ["lognuc", "depth", "ngenes"]


def zcol_by_region(X, reg, mask):
    """Standardize each column of X within region over rows where mask is True; other rows -> 0."""
    Z = np.zeros_like(X, dtype=float)
    for r in np.unique(reg):
        ii = np.where((reg == r) & mask)[0]
        if len(ii) < 5: continue
        x = X[ii]; ok = ~np.isnan(x)
        n = ok.sum(0); n = np.where(n < 3, np.nan, n)
        mu = np.nansum(x, 0) / n; sd = np.sqrt(np.nansum((x - mu) ** 2, 0) / (n - 1))
        z = (x - mu) / np.where(sd > 0, sd, np.nan)
        Z[ii] = np.nan_to_num(z, nan=0.0)
    return Z


def topmask(W, ntop):
    """Keep the ntop largest |entries| of each column, zero elsewhere."""
    idx = np.argpartition(-np.abs(W), ntop, axis=0)[:ntop]
    M = np.zeros_like(W); np.put_along_axis(M, idx, np.take_along_axis(W, idx, 0), 0)
    return M, idx


def matched_random(sel, w, bins, B, rng):
    """B random gene sets matched to `sel` by bin, carrying weights w in random order. Returns G x B matrix."""
    G = len(bins); M = np.zeros((G, B))
    need = np.bincount(bins[sel], minlength=bins.max() + 1)
    members = [np.where(bins == b)[0] for b in range(bins.max() + 1)]
    for j in range(B):
        idx = np.concatenate([rng.choice(members[b], need[b], replace=False) for b in np.nonzero(need)[0]])
        M[idx, j] = rng.permutation(w)
    return M


def deviation(S, g, cov, min_n=20, keep=None):
    """Within-region standardized residual of each column of S on cov. S: n x k."""
    D = np.full(S.shape, np.nan)
    okc = g[cov].notna().all(1).values & ~np.isnan(S[:, 0])
    if keep is not None: okc &= keep
    for r in g.region.unique():
        ii = np.where((g.region.values == r) & okc)[0]
        if len(ii) < min_n: continue
        D[ii] = cm.zs(cm.resid(S[ii], g.loc[ii, cov].values.astype(float)))
    return D


def pair_types(cells):
    """Index arrays of cell pairs by type; cells = list of (subclass, region)."""
    ss, sr, dd = [], [], []
    for i, j in itertools.combinations(range(len(cells)), 2):
        a, b = cells[i], cells[j]
        if a[0] == b[0] and a[1] != b[1]: ss.append((i, j))
        elif a[0] != b[0] and a[1] == b[1]: sr.append((i, j))
        elif a[0] != b[0] and a[1] != b[1]: dd.append((i, j))
    return [np.array(x).T if len(x) else np.zeros((2, 0), int) for x in (ss, sr, dd)]


def agreement(M, types, min_periods=30):
    """Mean pairwise correlation over donors by pair type. M: donors x cells (NaN allowed)."""
    C = pd.DataFrame(M).corr(min_periods=min_periods).values
    out = []
    for t in types:
        v = C[t[0], t[1]] if t.shape[1] else np.array([np.nan])
        out.append(float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
    return out


def dementia_stats(R, don, covsets=cm.COVSETS, outcome="dementia", extra=()):
    """Partial Spearman of R (Series by donor) with outcome for each covariate set."""
    res = {}
    for name, cov in covsets.items():
        cov = list(cov) + list(extra)
        d = pd.concat([R.rename("R"), don[[outcome] + cov]], axis=1).dropna()
        res[name] = (cm.partial_spearman(d.R.values, d[outcome].values, d[cov].values), len(d))
    return res


def run(tag, subclasses=None, min_nuc=50, ntop=500, target="cps_local", kind="main", extra_cov=(), drop_severe=False,
        cons_regions=tuple(cm.CORE), B1=1000, B2=500, B1c=300, nperm=10000, nboot=2000, seed=cm.SEED, save=True, verbose=True):
    t0 = time.time()
    out = f"{cm.OUT}/{tag}"; os.makedirs(out, exist_ok=True)
    don = cm.load_donors(); subclasses = subclasses or cm.primary_subclasses()
    fold_of = cm.folds(don.index)
    rng = np.random.default_rng(seed)
    donors = np.array(sorted(don.index)); dpos = {d: i for i, d in enumerate(donors)}
    # stratified donor permutations of the pathology profiles for null 2 (same for all subclasses)
    loc = cm.load_local().drop_duplicates(["donor", "region"])
    tgt = loc.pivot(index="donor", columns="region", values=target).reindex(index=donors, columns=cm.REGIONS)
    wide = tgt[["AnG", "FI", "ITG"]].notna().all(1).values if all(c in tgt for c in ["AnG", "FI", "ITG"]) else np.zeros(len(donors), bool)
    perms = np.empty((B2, len(donors)), dtype=int)
    for p in range(B2):
        pi = np.arange(len(donors))
        for s in (True, False):
            ii = np.where(wide == s)[0]; pi[ii] = rng.permutation(ii)
        perms[p] = pi
    rows = []; cells = []; Dn = {"1a": [], "1b": [], "1c": [], "2": []}; Dreal = []
    info = {}
    data = {c: cm.load_subclass(c, min_nuc=min_nuc, kind=kind) for c in subclasses}
    universe = np.array(sorted(set.intersection(*[set(v[2]) for v in data.values()])))
    sets_c = [rng.choice(len(universe), min(ntop, len(universe)), replace=False) for _ in range(B1c)]
    wref = None
    for c in subclasses:
        L, g, genes = data.pop(c)
        V0 = cm.region_resid(L, g, [])
        ok = ~np.isnan(V0[:, 0])
        reg = g.region.values; dn = g.donor.values; fo = fold_of.reindex(dn).values
        if extra_cov and any(k in ("st1", "st2") for k in extra_cov):
            P = cm.supertype_pcs(c, g); g["st1"] = P[:, 0]; g["st2"] = P[:, 1]
        x = np.array([tgt.at[d, r] for d, r in zip(dn, reg)], dtype=float)
        ri = np.array([cm.REGIONS.index(r) for r in reg]); di = np.array([dpos[d] for d in dn])
        Xp = tgt.values[perms[:, di], ri[None, :]].T if B2 else np.zeros((len(g), 0))   # n x B2 permuted targets
        # bins for the matched nulls
        gcore = np.isin(reg, cm.CORE) & ok
        gg = g[gcore]; cnt = gg.groupby("donor").size(); keepd = gg.donor.isin(cnt[cnt >= 2].index).values
        icc = cm.icc_unbalanced(V0[gcore][keepd], pd.factorize(gg.donor.values[keepd])[0])
        mexp = L.mean(0)
        dec = pd.qcut(pd.Series(mexp).rank(method="first"), 10, labels=False).values
        qui = pd.qcut(pd.Series(icc).rank(method="first"), 5, labels=False).values
        bins_a = dec; bins_b = dec * 5 + qui
        score = np.full(len(g), np.nan); S1a = np.full((len(g), B1), np.nan); S1b = np.full((len(g), B1), np.nan); S2 = np.full((len(g), B2), np.nan)
        selgenes = {}
        for f in range(5):
            tr = ok & (fo != f) & ~np.isnan(x); te = ok & (fo == f)
            Vtr = V0[tr]; Vte = V0[te]
            xt = zcol_by_region(x[tr][:, None], reg[tr], np.ones(tr.sum(), bool))[:, 0]
            w = Vtr.T @ xt / tr.sum()
            top = np.argpartition(-np.abs(w), ntop)[:ntop]; wt = w[top]
            score[te] = Vte[:, top] @ wt / np.abs(wt).sum()
            selgenes[f] = pd.Series(wt, index=genes[top])
            if B1:
                S1a[te] = Vte @ matched_random(top, wt, bins_a, B1, rng) / np.abs(wt).sum()
                S1b[te] = Vte @ matched_random(top, wt, bins_b, B1, rng) / np.abs(wt).sum()
            if B2:
                trp = ok & (fo != f)
                Xz = zcol_by_region(Xp[trp], reg[trp], np.ones(trp.sum(), bool))
                W = V0[trp].T @ Xz / trp.sum()
                Wm, _ = topmask(W, ntop)
                S2[te] = Vte @ Wm / np.abs(Wm).sum(0)
        if wref is None: wref = np.sort(selgenes[0].values)[:len(sets_c[0])] if B1c else None
        S1c = np.full((len(g), B1c), np.nan)
        if B1c:
            pos = pd.Series(np.arange(len(genes)), index=genes).reindex(universe).values
            rng_c = np.random.default_rng(seed + 7)               # same weight order for every subclass
            Mc = np.zeros((len(genes), B1c))
            for j in range(B1c): Mc[pos[sets_c[j]], j] = rng_c.permutation(wref)
            S1c[ok] = V0[ok] @ Mc / np.abs(wref).sum()
        keep = (g.severe.values == 0) if drop_severe else None
        cov = DEV_COV + list(extra_cov)
        D = deviation(score[:, None], g, cov, keep=keep)[:, 0]
        D1c = deviation(S1c, g, cov, keep=keep) if B1c else None
        ST = deviation(score[:, None], g, TECH)[:, 0]
        D1a = deviation(S1a, g, cov, keep=keep) if B1 else None
        D1b = deviation(S1b, g, cov, keep=keep) if B1 else None
        D2 = deviation(S2, g, cov, keep=keep) if B2 else None
        for r in cm.REGIONS:
            ii = np.where((reg == r) & ~np.isnan(D))[0]
            if len(ii) < 20: continue
            cells.append((c, r))
            v = np.full(len(donors), np.nan); v[di[ii]] = D[ii]; Dreal.append(v)
            for key, Dm, Bn in (("1a", D1a, B1), ("1b", D1b, B1), ("1c", D1c, B1c), ("2", D2, B2)):
                if Bn:
                    m = np.full((len(donors), Bn), np.nan, dtype=np.float32); m[di[ii]] = Dm[ii]; Dn[key].append(m)
        rows.append(pd.DataFrame({"subclass": c, "donor": dn, "region": reg, "score": score, "D": D, "S_T": ST, "n_nuclei": g.n_nuclei.values}))
        wr = [float(pd.Series(score[reg == r]).corr(pd.Series(x[reg == r]), method="spearman")) for r in cm.CORE if ((reg == r) & ~np.isnan(score)).sum() >= 20]
        info[c] = {"n_genes": int(len(genes)), "n_samples": int(ok.sum()), "corr_score_target": float(np.mean(wr)) if wr else float("nan"),
                   "genes_in_all_folds": int(len(set.intersection(*[set(s.index) for s in selgenes.values()])))}
        if save:
            pd.concat(selgenes, axis=1).to_csv(f"{out}/weights_{c}.csv")
        if verbose: print(f"  {c}: genes {len(genes)}, samples {int(ok.sum())}, score~target {info[c]['corr_score_target']:.2f}, {time.time() - t0:.0f}s", flush=True)
    long = pd.concat(rows, ignore_index=True)
    Dreal = np.array(Dreal).T                                    # donors x cells
    cells_df = pd.DataFrame(cells, columns=["subclass", "region"])
    cons_cells = np.where(cells_df.region.isin(cons_regions))[0]

    def consensus(M):                                            # M: donors x cells (x B)
        sub = M[:, cons_cells]
        n = (~np.isnan(sub)).sum(1)
        R = np.nansum(sub, 1) / np.where(n == 0, np.nan, n)
        return np.where(n >= 0.5 * len(cons_cells), R, np.nan) if R.ndim == 1 else np.where((n >= 0.5 * len(cons_cells)), R, np.nan)

    R = pd.Series(consensus(Dreal), index=donors, name="R")
    res = {"tag": tag, "subclasses": subclasses, "n_cells": int(len(cells)), "n_cons_cells": int(len(cons_cells)), "n_donors_R": int(R.notna().sum()),
           "options": {"min_nuc": min_nuc, "ntop": ntop, "target": target, "kind": kind, "extra_cov": list(extra_cov), "drop_severe": drop_severe,
                       "cons_regions": list(cons_regions), "B1": B1, "B2": B2, "B1c": B1c, "seed": seed, "n_universe_1c": int(len(universe))}, "per_subclass": info}
    # ---- nulls: consensus per draw
    Rn = {}
    for key in Dn:
        if len(Dn[key]):
            A = np.stack(Dn[key], axis=1)                        # donors x cells x B
            sub = A[:, cons_cells, :]; n = (~np.isnan(sub)).sum(1)
            Rb = np.nansum(sub, 1) / np.where(n == 0, np.nan, n)
            Rn[key] = np.where(n >= 0.5 * len(cons_cells), Rb, np.nan); Dn[key] = A
    # ---- 5.2 dementia association
    res["dementia"] = {}
    for name, cov in cm.COVSETS.items():
        d = pd.concat([R, don[["dementia"] + cov]], axis=1).dropna()
        Z = d[cov].values; y = d.dementia.values; xr = d.R.values
        r, p_fl = cm.freedman_lane(xr, y, Z, nperm=nperm, seed=seed)
        ci = cm.boot_ci(lambda ix: cm.partial_spearman(xr[ix], y[ix], Z[ix]), len(d), nboot=nboot, seed=seed)
        e = {"r": r, "ci95": ci, "n": int(len(d)), "p_freedman_lane": p_fl}
        for key, Rb in Rn.items():
            ix = [dpos[k] for k in d.index]
            nul = np.array([cm.partial_spearman(Rb[ix, b], y, Z) for b in range(Rb.shape[1])])
            e[f"null{key}_abs_q50_q95"] = [float(np.nanquantile(np.abs(nul), .5)), float(np.nanquantile(np.abs(nul), .95))]
            e[f"p_null{key}"] = cm.emp_p(r, nul)
        ps = [e["p_freedman_lane"]] + [e[k] for k in ("p_null1b", "p_null2") if k in e]
        e["p_governing"] = float(max(ps))
        res["dementia"][name] = e
    # ---- 5.3 agreement by pair type, CORE and all regions
    res["agreement"] = {}
    for label, regs in (("CORE", cm.CORE), ("ALL", cm.REGIONS)):
        ci_ = np.where(cells_df.region.isin(regs))[0]
        types = pair_types([cells[i] for i in ci_])
        obs = agreement(Dreal[:, ci_], types)
        e = {"same_subclass_other_region": obs[0], "other_subclass_same_region": obs[1], "other_subclass_other_region": obs[2],
             "share_donor": obs[2], "share_donor_x_subclass": obs[0] - obs[2], "share_donor_x_region": obs[1] - obs[2],
             "share_residual": 1 - obs[0] - obs[1] + obs[2]}
        for key in ("1a", "1b", "1c", "2"):
            if isinstance(Dn[key], np.ndarray):
                A = Dn[key][:, ci_, :]; nb = min(A.shape[2], 300)
                nul = np.array([agreement(A[:, :, b], types) for b in range(nb)])
                e[f"null{key}"] = {nm: {"q025": float(np.nanquantile(nul[:, k], .025)), "q50": float(np.nanquantile(nul[:, k], .5)), "q975": float(np.nanquantile(nul[:, k], .975)),
                                         "p_upper": float(((nul[:, k] >= obs[k]).sum() + 1) / (nb + 1))}
                                   for k, nm in enumerate(["same_subclass_other_region", "other_subclass_same_region", "other_subclass_other_region"])}
        res["agreement"][label] = e
    # consensus by region (mean over subclasses) and its pairwise correlation
    reg_cons = pd.DataFrame({r: np.nanmean(Dreal[:, np.where(cells_df.region == r)[0]], 1) if (cells_df.region == r).any() else np.nan for r in cm.REGIONS}, index=donors)
    cc = reg_cons.corr(min_periods=25)
    iu = np.triu_indices(len(cm.REGIONS), 1); v = cc.values[iu]
    res["consensus_region_pairs"] = {"median": float(np.nanmedian(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                                     "core_pairs": {f"{a}-{b}": float(cc.at[a, b]) for a, b in itertools.combinations(cm.CORE, 2)}}
    if save:
        long.to_csv(f"{out}/sample_scores.csv", index=False)
        R.to_frame().join(reg_cons.add_prefix("cons_")).to_csv(f"{out}/donor_response.csv")
        cells_df.to_csv(f"{out}/cells.csv", index=False)
        cc.to_csv(f"{out}/consensus_region_corr.csv")
        np.save(f"{out}/Dreal.npy", Dreal)
        for key, Rb in Rn.items(): np.save(f"{out}/Rnull_{key}.npy", Rb.astype(np.float32))
        json.dump(res, open(f"{out}/response.json", "w"), indent=1)
    res["_seconds"] = time.time() - t0
    return res, R, long


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    res, R, long = run(tag)
    print(json.dumps({k: res[k] for k in ("n_cells", "n_donors_R", "dementia", "agreement", "consensus_region_pairs")}, indent=1))
