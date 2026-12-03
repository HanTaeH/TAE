"""Measurement error in pathology (plan section 5.5, with the change of 2026-12-03 in CHANGELOG.md).

Question: can the association of the response score with dementia "beyond pathology" be produced by
  pathology that is measured with error?
Method: the donor score Q is the mean over CORE regions and primary subclasses of the technical-only
  residual score (not the pathology-residualized deviation, whose construction makes it correlate with the
  error of the pathology measure). Pathology enters as domain composites built from two independent
  modalities (staging by the neuropathologist and image quantification). Under classical independent
  error the covariance of the true covariates equals the observed one with each error-prone variance
  multiplied by its reliability; the partial correlation of Q and dementia given the true covariates
  follows from that matrix. Reliabilities: a common grid, and empirical values (standardized alpha).
  A simulation without any person-level response checks the correction under a binary outcome.
Inputs: sample_scores.csv of the main response run; donor table (common.load_donors).
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm

DOM = {"amyloid": ["thal", "cerad", "q_a6e10"], "tau": ["braak", "q_at8"], "tdp": ["late", "q_tdp"], "asyn": ["lewy", "q_asyn"]}
AD = ["thal", "cerad", "q_a6e10", "braak", "q_at8"]
OTHER = ["age", "female", "PMI"]
GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def z(v):
    return (v - v.mean()) / v.std(ddof=1)


def alpha(df):
    k = df.shape[1]
    if k < 2: return np.nan
    c = df.corr().values; rbar = c[np.triu_indices(k, 1)].mean()
    return float(k * rbar / (1 + (k - 1) * rbar))


def neun_alpha():
    loc = cm.load_local(); w = loc[loc.region.isin(cm.CORE) & (loc.lec_from_mec == 0)].pivot(index="donor", columns="region", values="neun")
    return alpha(w.dropna())


def build(d, split=True, neuron=True, single=("caa", "arterio")):
    """Return covariate frame, dict of empirical reliabilities, list of error-prone columns."""
    X = pd.DataFrame(index=d.index); rel = {}
    doms = dict(DOM) if split else {"ad": AD, "tdp": DOM["tdp"], "asyn": DOM["asyn"]}
    for k, cols in doms.items():
        zz = d[cols].apply(z); X[k] = z(zz.mean(1)); rel[k] = alpha(zz)
    for k in single: X[k] = z(d[k]); rel[k] = np.nan
    if neuron: X["neuron"] = z(d["q_neun"]); rel["neuron"] = np.nan
    err = list(X.columns)
    for k in OTHER: X[k] = z(d[k])
    return X, rel, err


def partial_corrected(q, y, X, err, lam):
    """lam: dict column -> reliability (1 = no error). Returns corrected partial correlation or nan."""
    Z = X.values; n = len(q)
    A = np.column_stack([z(q), z(y), Z]); S = np.cov(A, rowvar=False)
    Szz = S[2:, 2:].copy()
    for j, c in enumerate(X.columns):
        if c in err: Szz[j, j] -= (1 - lam.get(c, 1.0)) * S[2 + j, 2 + j]
    if np.linalg.eigvalsh(Szz).min() < 1e-6: return np.nan
    B = np.linalg.solve(Szz, S[2:, :2])
    P = S[:2, :2] - S[:2, 2:] @ B
    if P[0, 0] <= 0 or P[1, 1] <= 0: return np.nan
    return float(P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]))


def scenario(d, q, y, split, neuron, cols_keep=None, nboot=2000, seed=cm.SEED, emp_extra=None):
    X, rel, err = build(d, split=split, neuron=neuron)
    if cols_keep is not None:
        X = X[[c for c in X.columns if c in cols_keep or c in OTHER]]; err = [c for c in err if c in X.columns]
    if emp_extra: rel.update(emp_extra)
    rng = np.random.default_rng(seed)
    out = {"covariates": list(X.columns), "n": int(len(d)), "empirical_reliability": {k: (None if not np.isfinite(v) else round(v, 3)) for k, v in rel.items() if k in X.columns}}
    idx = [rng.integers(0, len(d), len(d)) for _ in range(nboot)]

    def boot(lamf):
        v = []
        for ix in idx:
            dd = d.iloc[ix]; Xb, relb, errb = build(dd, split=split, neuron=neuron)
            if cols_keep is not None:
                Xb = Xb[[c for c in Xb.columns if c in cols_keep or c in OTHER]]; errb = [c for c in errb if c in Xb.columns]
            if emp_extra: relb.update(emp_extra)
            v.append(partial_corrected(q[ix], y[ix], Xb, errb, lamf(relb, errb)))
        v = np.array(v, float); ok = np.isfinite(v)
        return ([float(np.quantile(v[ok], .025)), float(np.quantile(v[ok], .975))] if ok.sum() > 0.5 * len(v) else [None, None]), float(ok.mean())

    out["grid"] = {}
    for lam in GRID:
        f = lambda r, e, lam=lam: {c: lam for c in e}
        est = partial_corrected(q, y, X, err, f(rel, err)); ci, adm = boot(f)
        out["grid"][str(lam)] = {"r": None if not np.isfinite(est) else est, "ci95": ci, "admissible_share_of_bootstraps": adm}
    f = lambda r, e: {c: (r[c] if np.isfinite(r.get(c, np.nan)) else 1.0) for c in e}
    est = partial_corrected(q, y, X, err, f(rel, err)); ci, adm = boot(f)
    out["empirical"] = {"r": None if not np.isfinite(est) else est, "ci95": ci, "admissible_share_of_bootstraps": adm}
    tip = [lam for lam in GRID if out["grid"][str(lam)]["r"] is None or out["grid"][str(lam)]["ci95"][0] is None or out["grid"][str(lam)]["ci95"][0] <= 0]
    out["largest_reliability_with_interval_covering_zero_or_inadmissible"] = max(tip) if tip else None
    return out


def simulate(n, a, rel_ind, direct=0.0, nrep=2000, seed=cm.SEED):
    """One latent severity T. Indicators P_j with reliability rel_ind; Q = a T + noise (no own effect unless direct>0);
    Y = 1[T + direct * (noise of Q) + logistic noise > 0]. Returns mean naive and corrected partial correlations."""
    rng = np.random.default_rng(seed); naive = []; corr = []
    for _ in range(nrep):
        T = rng.standard_normal(n); u = rng.standard_normal(n)
        P = np.column_stack([np.sqrt(r) * T + np.sqrt(1 - r) * rng.standard_normal(n) for r in rel_ind])
        Q = a * T + np.sqrt(1 - a ** 2) * u
        Y = (1.2 * T + direct * u + rng.logistic(size=n) > 0).astype(float)
        zz = pd.DataFrame(P).apply(z); comp = z(zz.mean(1)); al = alpha(zz)
        X = pd.DataFrame({"p": comp})
        naive.append(partial_corrected(Q, Y, X, ["p"], {"p": 1.0})); corr.append(partial_corrected(Q, Y, X, ["p"], {"p": al}))
    naive = np.array(naive); corr = np.array(corr)
    return {"n": n, "a": a, "indicator_reliability": rel_ind, "direct": direct, "naive_mean": float(np.nanmean(naive)),
            "corrected_mean": float(np.nanmean(corr)), "corrected_sd": float(np.nanstd(corr)),
            "naive_share_p_lt_0.05": float((np.abs(naive) > 1.96 / np.sqrt(n - 3)).mean()),
            "corrected_q025_q975": [float(np.nanquantile(corr, .025)), float(np.nanquantile(corr, .975))]}


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/measurement_error"; os.makedirs(out, exist_ok=True)
    long = pd.read_csv(f"{cm.OUT}/{tag}/sample_scores.csv"); don = cm.load_donors()
    core = long[long.region.isin(cm.CORE)].dropna(subset=["S_T"])
    ncell = core.groupby(["subclass", "region"]).ngroups
    q = core.groupby("donor").S_T.agg(["mean", "size"]); q = q[q["size"] >= 0.5 * ncell]["mean"].rename("Q")
    d = don.join(q, how="inner").dropna(subset=AD + DOM["tdp"] + DOM["asyn"] + ["caa", "arterio", "q_neun", "Q"] + OTHER)
    Q = d.Q.values; Y = d.dementia.values
    na = neun_alpha()
    res = {"n": int(len(d)), "neun_alpha_three_regions": na,
           "corr_Q_with": {k: float(np.corrcoef(Q, z(d[k]))[0, 1]) for k in ["cps_global", "braak", "q_at8", "dementia"]}}
    res["A_ad_composite"] = scenario(d, Q, Y, split=False, neuron=False, cols_keep=["ad"])
    res["B_split"] = scenario(d, Q, Y, split=True, neuron=False)
    res["B_ad"] = scenario(d, Q, Y, split=False, neuron=False)
    res["C_split"] = scenario(d, Q, Y, split=True, neuron=True, emp_extra={"neuron": na})
    res["C_ad"] = scenario(d, Q, Y, split=False, neuron=True, emp_extra={"neuron": na})
    aobs = abs(res["corr_Q_with"]["q_at8"])
    res["simulation"] = [simulate(n, a, rel, direct, nrep=(2000 if n < 1000 else 300))
                         for n in (84, 20000) for a in (round(aobs, 2), 0.5) for rel in ([0.8, 0.8], [0.9, 0.7, 0.6]) for direct in (0.0, 0.6)]
    json.dump(res, open(f"{out}/measurement_error.json", "w"), indent=1)
    for k in ("A_ad_composite", "B_split", "B_ad", "C_split", "C_ad"):
        s = res[k]
        print(k, "n", s["n"], "rel", s["empirical_reliability"])
        print("   grid:", {lam: (None if v["r"] is None else round(v["r"], 3), [None if x is None else round(x, 2) for x in v["ci95"]], round(v["admissible_share_of_bootstraps"], 2)) for lam, v in s["grid"].items()})
        print("   empirical:", s["empirical"], "tipping:", s["largest_reliability_with_interval_covering_zero_or_inadmissible"])
    for s in res["simulation"]: print("  sim", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
