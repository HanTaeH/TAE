"""Power of two tests for a small composition-independent component in bulk cohorts, alone and pooled.

Statistics (each against specificity-matched random genes that inherit the classifier's centroid rows):
  rho     neuron coupling, Spearman rho of the C-A score with the neuron marker score; upper tail
          (a composition-independent component weakens the negative coupling);
  unexpl  share of C-A score variance NOT explained by the five marker scores (1 - R^2, OLS with
          intercept); upper tail.

Design. Size is nominal by construction: the spike goes into random pseudo-classifiers, drawn from the same
specificity-matched distribution as the null but separately from the null sets, not into the classifier
itself (whose own offset from the null would otherwise enter the false-positive rate).
For each replicate a fresh pseudo-classifier g is drawn and X[g, j] + f * s_j * (C - A)_g is added, with s a
standard-normal donor component. The component's share of the C-A score variance is
var(score_f - score_0) / var(score_f) (the definition used in the SEA-AD within-subclass test); f is
calibrated per cohort so that the median share over 100 pilot replicates hits the target.
Pooling: Stouffer's method over the four cohorts' one-sided empirical p-values (unweighted and sqrt(n)
weighted), replicate i of each cohort spiked at the same target share. Empirical p = (k + 1) / (N + 1) is
capped at N / (N + 1) before conversion to z (p = 1 would give z = -inf).
Observed: the classifier's p-values per cohort and pooled, with the strength-matched unexplained share
(read from unexplained_share.json if present) pooled with and without GSE125583, where that null is
miscalibrated (Supplementary Note S8.3).

Usage: python small_signal_bulk.py --data <raw> --ref <seaad_mtg_reference.csv.gz> --out <dir> [--reps 400]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import neff_subtypes
from classifier_specificity import NEURONAL
from gse33000_null_followup import draw
from meta_reanalysis import ca_score
from pilot_gse33000 import CELL_MARKERS, NEURON_MARKERS, SEED, zscore_rows
from validate_cohorts import cohorts

COH = ("GSE33000_PFC", "GSE132903_MTG", "GSE118553_Temporal_Cortex", "GSE125583_FG")
SHARES = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
F_GRID = np.array([0, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .5, .75, 1.0, 1.5])


def cell_matrix(Z: pd.DataFrame, exclude: set) -> np.ndarray:
    cols = [Z.loc[[x for x in NEURON_MARKERS if x in Z.index and x not in exclude]].mean().values]
    for v in CELL_MARKERS.values():
        g = [x for x in v if x in Z.index and x not in exclude]
        cols.append(Z.loc[g].mean().values)
    return np.column_stack([np.ones(Z.shape[1])] + cols)


def unexplained(score: np.ndarray, M: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(M, score, rcond=None)
    r = score - M @ beta
    return float(r.var() / score.var())


def emp_p(null: np.ndarray, x: float) -> float:
    return ((null >= x).sum() + 1) / (len(null) + 1)


def stouffer(p: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """p: cohorts x reps (already capped). Returns pooled one-sided p per replicate."""
    z = stats.norm.isf(p)
    w = np.ones(p.shape[0]) if w is None else np.asarray(w, float)
    return stats.norm.sf((w[:, None] * z).sum(0) / np.sqrt((w ** 2).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--n-null", type=int, default=1000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1717)
    _, cls = neff_subtypes.load_centroids(a.data / "neff2021")
    ref = pd.read_csv(a.ref, index_col=0)
    ref = ref[~ref.index.duplicated()]
    ratio = np.log2((ref[NEURONAL].max(axis=1) + 1) / (ref[[c for c in ref.columns if c not in NEURONAL]].max(axis=1) + 1))
    sc = pd.Series(np.where(ratio > 1, 2, np.where(ratio < -1, 0, 1)), index=ref.index)
    marker = set(NEURON_MARKERS) | {g for v in CELL_MARKERS.values() for g in v}
    pv, info = {}, {}
    cap = a.n_null / (a.n_null + 1)
    for cname, ce, cm in cohorts(a.data):
        if cname not in COH:
            continue
        ce = ce[cm.index].loc[:, (cm["group"] == "AD").values]
        cg = list(cls.index.intersection(ce.index))
        cc = cls.loc[cg].sub(cls.loc[cg].mean(axis=1), axis=0)
        contrast = (cls.loc[cg, "C"] - cls.loc[cg, "A"]).values
        dec = pd.qcut(ce.mean(axis=1).rank(method="first"), 10, labels=False).astype(str)
        st_s = dec + "_" + sc.reindex(ce.index).fillna(3).astype(int).astype(str)
        pool = ce.index.difference(cg).difference(list(marker))
        Z = zscore_rows(ce)
        M = cell_matrix(Z, set(cg))
        nA = Z.shape[1]

        def stats_of(score):
            return stats.spearmanr(score, M[:, 1])[0], unexplained(score, M)
        obs = stats_of(ca_score(Z.loc[cg], cc).values)
        nulls = np.array([stats_of(ca_score(Z.loc[g].set_axis(cg), cc).values)
                          for g in draw(rng, cg, st_s, pool, a.n_null)])
        Xraw = ce

        def rep(f, g=None, s=None):
            g = draw(rng, cg, st_s, pool, 1)[0] if g is None else g
            s = rng.standard_normal(nA) if s is None else s
            X = Xraw.loc[g].values.astype(float)
            s0 = ca_score(zscore_rows(pd.DataFrame(X)), cc.set_axis(range(len(cg)))).values
            if f == 0:
                return s0, 0.0
            sf = ca_score(zscore_rows(pd.DataFrame(X + f * np.outer(contrast, s))), cc.set_axis(range(len(cg)))).values
            return sf, float(np.var(sf - s0) / np.var(sf))
        pilot = []
        pil_sets = [(draw(rng, cg, st_s, pool, 1)[0], rng.standard_normal(nA)) for _ in range(100)]
        for f in F_GRID:
            pilot.append(np.median([rep(f, g, s)[1] for g, s in pil_sets]) if f > 0 else 0.0)
        pilot = np.maximum.accumulate(pilot) + np.arange(len(F_GRID)) * 1e-9
        fmap = {v: float(np.interp(v, pilot, F_GRID)) for v in SHARES}
        P = {"rho": np.zeros((len(SHARES), a.reps)), "unexpl": np.zeros((len(SHARES), a.reps))}
        got = np.zeros((len(SHARES), a.reps))
        for i, v in enumerate(SHARES):
            for j in range(a.reps):
                score, share = rep(fmap[v])
                r, u = stats_of(score)
                P["rho"][i, j] = min(emp_p(nulls[:, 0], r), cap)
                P["unexpl"][i, j] = min(emp_p(nulls[:, 1], u), cap)
                got[i, j] = share
        pv[cname] = P
        info[cname] = {"n_ad": nA, "obs_rho": round(float(obs[0]), 3), "obs_unexplained": round(float(obs[1]), 3),
                       "null_rho_median": round(float(np.median(nulls[:, 0])), 3),
                       "null_unexplained_median": round(float(np.median(nulls[:, 1])), 3),
                       "p_upper_rho_obs": round(min(emp_p(nulls[:, 0], obs[0]), cap), 4),
                       "p_upper_unexplained_obs": round(min(emp_p(nulls[:, 1], obs[1]), cap), 4),
                       "f_for_share": {str(k): round(x, 4) for k, x in fmap.items()},
                       "achieved_share_median": dict(zip(map(str, SHARES), np.round(np.median(got, axis=1), 3).tolist()))}
        print(cname, json.dumps(info[cname]), flush=True)
    names = list(pv)
    w = np.sqrt([info[c]["n_ad"] for c in names])
    rows = []
    for stat in ("rho", "unexpl"):
        for i, v in enumerate(SHARES):
            mat = np.array([pv[c][stat][i] for c in names])
            row = {"statistic": stat, "share": v}
            for k, c in enumerate(names):
                d = (mat[k] < .05).mean()
                row[c] = round(float(d), 3)
                row[c + "_mcse"] = round(float(np.sqrt(d * (1 - d) / a.reps)), 3)
            for lab, ww in (("stouffer", None), ("stouffer_sqrt_n", w)):
                d = (stouffer(mat, ww) < .05).mean()
                row[lab] = round(float(d), 3)
                row[lab + "_mcse"] = round(float(np.sqrt(d * (1 - d) / a.reps)), 3)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "small_signal_bulk_power.csv", index=False)

    def at(col, stat, x):
        d = df[df.statistic == stat]
        pw = np.maximum.accumulate(d[col].values)
        if pw[1:].max() < x:
            return None
        return round(float(np.interp(x, pw[1:] + np.arange(len(pw) - 1) * 1e-9, d.share.values[1:])), 3)
    summ = {stat: {col: {"size": float(df[(df.statistic == stat) & (df.share == 0)][col].iloc[0]),
                         "share_at_50pct": at(col, stat, .5), "share_at_80pct": at(col, stat, .8)}
                   for col in names + ["stouffer", "stouffer_sqrt_n"]} for stat in ("rho", "unexpl")}
    # observed pooled p-values (classifier), capped
    observed = {}
    for stat, key in (("rho", "p_upper_rho_obs"), ("unexpl", "p_upper_unexplained_obs")):
        p = np.array([[info[c][key]] for c in names])
        observed[f"{stat}_spec"] = {"stouffer_p": round(float(stouffer(p)[0]), 4),
                                    "stouffer_sqrt_n_p": round(float(stouffer(p, w)[0]), 4)}
    uf = a.out / "unexplained_share.json"
    if uf.exists():
        u = json.loads(uf.read_text())
        for lab, sel in (("all4", names), ("without_GSE125583", [c for c in names if c != "GSE125583_FG"])):
            for null in ("spec", "strength_tertile"):
                nn = u[sel[0]][null]
                p = np.array([[min(u[c][null]["p_upper"], cap)] for c in sel])
                ww = np.sqrt([u[c]["n_ad"] for c in sel])
                observed[f"unexpl_{null}_{lab}"] = {"stouffer_p": round(float(stouffer(p)[0]), 4),
                                                    "stouffer_sqrt_n_p": round(float(stouffer(p, ww)[0]), 4)}
    out = {"design": "spike into random specificity-matched pseudo-classifiers; share = var(change)/var(spiked)",
           "reps": a.reps, "n_null": a.n_null, "cohorts": info, "summary": summ, "observed_pooled": observed}
    (a.out / "small_signal_bulk.json").write_text(json.dumps(out, indent=2))
    print(df.to_string())
    print(json.dumps({"summary": summ, "observed_pooled": observed}, indent=1))


if __name__ == "__main__":
    main()
