"""D1 benchmark applied to ALS molecular subtypes (Tam 2019 ALS-Ox / ALS-Glia / ALS-TE; O'Neill 2025 DANCer).

Question: O'Neill et al. 2025 (Cell Rep 44:115402) state that ALS subtypes "cannot be explained purely by changes in
cell composition", on single-nucleus evidence. Here the same question is asked of the bulk classifier with the
tests of the D1 study (cell-type-matched random-gene null, spike-in power, composition adjustment).

Inputs
  --counts  features x samples raw counts (csv/tsv[.gz]; first column feature id = gene symbol or TE family)
  --meta    one row per sample: sample_id, donor_id, tissue, group (ALS / Control / ...), optional
            rin, platform, sex, age, duration_months
  --tissue  substring selecting the tissue (e.g. "Cortex", "Spinal")
Cortex (DANCer, ALS samples)
  T1 composition share: R^2 of the two DANCer logits on five cell scores (neuron, astrocyte, microglia,
     oligodendrocyte, endothelial marker scores, as in D1) and on NNLS SEA-AD proportions (CLR);
     Spearman of the Glia-vs-Ox logit with the neuron score.
  T2 matched null: module membership re-drawn within strata of expression decile x SEA-AD specificity class
     (TE features within TE features), module sizes kept, network unchanged. Per draw: R^2 of logits on cell
     scores and agreement (kappa) with the real calls. Empirical p for "real classifier carries less
     composition than matched random modules" (lower tail of R^2).
  T3 composition-adjusted calls: cell scores regressed out of every feature, eigengenes recomputed, network
     applied; kappa with original calls and class proportions.
  T4 spike-in power: a composition-independent Glia-vs-Ox direction (gene coefficient of the Glia indicator
     adjusted for cell scores) is added as f * s_j * direction with s_j ~ N(0,1); detection = unexplained share
     (1 - R^2) of the Glia-vs-Ox logit above the T2 null 95th percentile.
  T5 survival: disease duration by subtype; Cox PH (all donors deceased) for ALS-Glia vs rest, unadjusted and
     adjusted for cell scores; neuron score alone. Donor-level (first sample per donor) to avoid pseudo-replication.
Spinal cord (de novo, as O'Neill: NMF k = 2 on ALS samples)
  T6 consensus NMF k=2 on the 2,000 most variable genes; balanced accuracy predicting the clusters from the five
     cell scores; share of between-cluster variance explained by them; same versus 200 cell-type-matched random
     gene sets of the same size.
Usage
  python als_benchmark.py --counts C --meta M --tissue Cortex --out DIR [--n-null 200]
  python als_benchmark.py --simulate --out DIR     (composition-only pseudo-bulk from SEA-AD; code check + prior)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dancer  # noqa: E402

REF = Path("/mnt/project-files/d1-data/seaad/seaad_mtg_reference.csv.gz")
NEURONAL = ["Exc", "Inh_SST", "Inh_PVALB", "Inh_other"]
SEED = 20261130
CELL_MARKERS = {  # D1 marker sets (src/pilot_gse33000.py) + spinal motor neuron markers for the neuron score
    "neuron": ["SNAP25", "SYT1", "STMN2", "GAP43", "VSNL1", "NEFL", "NEFM", "GAD1", "GAD2", "SST", "NRGN", "CALB1",
               "SLC17A7", "RBFOX3", "SYN1", "ENO2"],
    "astrocyte": ["GFAP", "AQP4", "ALDH1L1", "SLC1A3", "GJA1", "SLC1A2"],
    "microglia": ["CX3CR1", "P2RY12", "CSF1R", "C1QA", "AIF1", "TYROBP"],
    "oligodendrocyte": ["MBP", "MOG", "PLP1", "MOBP", "OLIG2", "MAG"],
    "endothelial": ["CLDN5", "FLT1", "VWF", "PECAM1", "ESAM"],
}
SPINAL_NEURON_EXTRA = ["CHAT", "SLC5A7", "PRPH", "NEFH", "SLC18A3"]


# ---------------------------------------------------------------- helpers
def zrows(df):
    z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1, ddof=0), axis=0)
    return z.fillna(0.0)


def cell_scores(vst: pd.DataFrame, spinal: bool = False) -> pd.DataFrame:
    mk = {k: list(v) for k, v in CELL_MARKERS.items()}
    if spinal:
        mk["neuron"] += SPINAL_NEURON_EXTRA
    Z = zrows(vst)
    return pd.DataFrame({k: Z.loc[Z.index.intersection(v)].mean() for k, v in mk.items()})


def marker_genes() -> set:
    return {g for v in CELL_MARKERS.values() for g in v} | set(SPINAL_NEURON_EXTRA)


def nnls_props(vst: pd.DataFrame, ref: pd.DataFrame, n_sig: int = 50) -> pd.DataFrame:
    lin = 2 ** vst - 1
    r = ref.loc[ref.index.intersection(lin.index)]
    sig = []
    for t in r.columns:
        fold = (r[t] + 1) / (r.drop(columns=t).max(axis=1) + 1)
        ok = (r[t] >= 10) & (fold >= 4)
        sig += fold[ok].sort_values(ascending=False).index[:n_sig].tolist()
    sig = list(dict.fromkeys(sig))
    S, M = r.loc[sig].values, lin.loc[sig].values
    P = np.array([nnls(S, M[:, j])[0] for j in range(M.shape[1])])
    P = P / np.where(P.sum(1, keepdims=True) > 0, P.sum(1, keepdims=True), 1)
    return pd.DataFrame(P, index=vst.columns, columns=r.columns)


def clr(P: pd.DataFrame) -> np.ndarray:
    L = np.log(P.values + 0.01)
    return (L - L.mean(1, keepdims=True))[:, :-1]


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def residualise(vst: pd.DataFrame, F: np.ndarray) -> pd.DataFrame:
    D = np.column_stack([np.ones(F.shape[0]), F])
    Y = vst.values.T
    B = np.linalg.lstsq(D, Y, rcond=None)[0]
    R = Y - D @ B + Y.mean(0)
    return pd.DataFrame(R.T, index=vst.index, columns=vst.columns)


def specificity_class(ref: pd.DataFrame) -> pd.Series:
    ratio = np.log2((ref[NEURONAL].max(axis=1) + 1) / (ref.drop(columns=NEURONAL).max(axis=1) + 1))
    return pd.Series(np.where(ratio > 1, "N", np.where(ratio < -1, "G", "U")), index=ref.index)


def strata(vst: pd.DataFrame, ref: pd.DataFrame) -> pd.Series:
    dec = pd.qcut(vst.mean(axis=1).rank(method="first"), 10, labels=False).astype(str)
    spec = specificity_class(ref).reindex(vst.index).fillna("absent")
    spec[vst.index.str.contains(":")] = "TE"
    return dec + "_" + spec


def null_colors(gc: pd.Series, st: pd.Series, rng) -> pd.Series:
    """Re-draw module membership within strata; features not in the data keep their colour (they are dropped
    from eigengene computation anyway)."""
    present = gc.index.intersection(st.index)
    new = gc.copy()
    s = st.loc[present]
    for k in s.unique():
        idx = present[s.values == k]
        new.loc[idx] = rng.permutation(gc.loc[idx].values)
    return new


def kappa(a, b):
    return float(cohen_kappa_score(a, b))


# ---------------------------------------------------------------- cortex: DANCer
def run_cortex(vst: pd.DataFrame, meta: pd.DataFrame, out: Path, n_null: int, ref: pd.DataFrame, rng,
               reps: int = 100) -> dict:
    model = dancer.load_model()
    gc = model["genes"]
    cov = dancer.coverage(vst.index, gc)
    res = {"n_samples": int(vst.shape[1]), "feature_coverage": {
        "genes_present": int(cov.present.sum()), "genes_total": int(cov.n.sum()),
        "te_total": int(cov.te.sum()), "te_present": int(vst.index.str.contains(":").sum())}}
    me = dancer.eigengenes(vst, gc)
    pred = dancer.predict(me, model)
    pred_rs = dancer.predict(dancer.eigengenes(vst, gc, rescale_n=dancer.N_TRAIN), model)
    res["calls"] = pred["subtype"].value_counts().to_dict()
    res["calls_rescaled_to_training_n"] = pred_rs["subtype"].value_counts().to_dict()
    res["kappa_rescaled_vs_default"] = kappa(pred["subtype"], pred_rs["subtype"])
    cs = cell_scores(vst)
    F = cs.values
    props = nnls_props(vst, ref)
    res["nnls_mean_props"] = props.mean().round(3).to_dict()
    lg = ("logit_glia_vs_ox", "logit_te_vs_ox")
    res["T1"] = {}
    for k in lg:
        y = pred[k].values
        res["T1"][k] = {"r2_cell_scores": round(r2(y, F), 3), "r2_nnls_clr": round(r2(y, clr(props)), 3),
                        "rho_neuron_score": round(float(stats.spearmanr(y, cs["neuron"])[0]), 3)}
    res["T1"]["mean_cell_scores_by_subtype"] = cs.groupby(pred["subtype"].values).mean().round(3).to_dict("index")
    res["T1"]["mean_nnls_by_subtype"] = props.groupby(pred["subtype"].values).mean().round(3).to_dict("index")

    # T2 matched null
    st = strata(vst, ref)
    nul = []
    cached = out / "T2_null_draws.csv"
    if cached.exists() and len(pd.read_csv(cached)) >= n_null:  # resume after interruption
        nul = pd.read_csv(cached).to_dict("records")
        n_null = 0
    for i in range(n_null):
        p0 = dancer.predict(dancer.eigengenes(vst, null_colors(gc, st, rng)), model)
        nul.append({"r2_glia": r2(p0["logit_glia_vs_ox"].values, F), "r2_te": r2(p0["logit_te_vs_ox"].values, F),
                    "kappa_real": kappa(pred["subtype"], p0["subtype"]),
                    **{"n_" + c: int((p0["subtype"] == c).sum()) for c in dancer.CLASSES}})
    nul = pd.DataFrame(nul)
    nul.to_csv(out / "T2_null_draws.csv", index=False)
    res["T2"] = {}
    for k, col in (("logit_glia_vs_ox", "r2_glia"), ("logit_te_vs_ox", "r2_te")):
        o = res["T1"][k]["r2_cell_scores"]
        v = nul[col].values
        res["T2"][k] = {"obs_r2": o, "null_median": round(float(np.median(v)), 3),
                        "null_q05_q95": [round(float(np.quantile(v, .05)), 3), round(float(np.quantile(v, .95)), 3)],
                        "p_lower_less_composition": round(float(((v <= o).sum() + 1) / (len(v) + 1)), 4)}
    res["T2"]["kappa_null_vs_real_median"] = round(float(nul.kappa_real.median()), 3)

    # T3 composition-adjusted calls
    adj = residualise(vst, F)
    pa = dancer.predict(dancer.eigengenes(adj, gc), model)
    res["T3"] = {"calls_adjusted": pa["subtype"].value_counts().to_dict(),
                 "kappa_adjusted_vs_original": round(kappa(pred["subtype"], pa["subtype"]), 3),
                 "crosstab": pd.crosstab(pred["subtype"], pa["subtype"]).to_dict()}

    pred.join(cs).join(props.add_prefix("nnls_")).join(pa[["subtype"]].rename(columns={"subtype": "subtype_adjusted"})) \
        .to_csv(out / "cortex_calls_scores.csv")
    (out / "report_T1_T3.json").write_text(json.dumps(res, indent=2, default=str))

    # T4 spike-in power along a composition-independent Glia-vs-Ox direction
    is_g = (pred["subtype"] == "ALS-Glia").values.astype(float)
    keep = pred["subtype"].isin(["ALS-Glia", "ALS-Ox"]).values
    if is_g[keep].sum() >= 5 and (1 - is_g[keep]).sum() >= 5:
        D = np.column_stack([np.ones(keep.sum()), F[keep], is_g[keep]])
        direction = np.linalg.lstsq(D, vst.values[:, keep].T, rcond=None)[0][-1]
    else:
        direction = None
    q95 = np.quantile(1 - nul["r2_glia"].values, .95)
    rows = []
    if direction is not None:
        X = vst.values
        n = X.shape[1]
        for f in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0):
            hit, share = 0, []
            for _ in range(reps):
                s = rng.standard_normal(n)
                Xs = pd.DataFrame(X + f * np.outer(direction, s), index=vst.index, columns=vst.columns)
                p1 = dancer.predict(dancer.eigengenes(Xs, gc), model)
                y = p1["logit_glia_vs_ox"].values
                un = 1 - r2(y, F)
                hit += un > q95
                share.append(np.corrcoef(y, s)[0, 1] ** 2)
            rows.append({"f": f, "detect": hit / reps, "signal_share_of_logit": round(float(np.median(share)), 3)})
            print("spike", rows[-1], flush=True)
    res["T4"] = rows

    # T5 survival at donor level
    res["T5"] = survival(pred, cs, meta)
    pred.join(cs).join(props.add_prefix("nnls_")).join(pa[["subtype"]].rename(columns={"subtype": "subtype_adjusted"})) \
        .to_csv(out / "cortex_calls_scores.csv")
    return res


def survival(pred, cs, meta) -> dict:
    if "duration_months" not in meta.columns:
        return {"note": "no duration column"}
    d = pred.join(cs).join(meta[["donor_id", "duration_months"]])
    d["duration_months"] = pd.to_numeric(d["duration_months"], errors="coerce")
    d = d.dropna(subset=["duration_months"]).drop_duplicates("donor_id")
    out = {"n_donors": int(len(d)),
           "median_duration_by_subtype": d.groupby("subtype")["duration_months"].median().to_dict(),
           "kruskal_p": float(stats.kruskal(*[g.values for _, g in d.groupby("subtype")["duration_months"]]).pvalue)
           if d["subtype"].nunique() > 1 else None}
    try:
        from statsmodels.duration.hazard_regression import PHReg
        t, ev = d["duration_months"].values, np.ones(len(d))
        glia = (d["subtype"] == "ALS-Glia").astype(float).values
        Fz = stats.zscore(d[list(CELL_MARKERS)].values, axis=0)
        for name, X in (("glia_unadjusted", glia[:, None]), ("glia_adj_cell_scores", np.column_stack([glia, Fz])),
                        ("neuron_score_only", Fz[:, [0]])):
            m = PHReg(t, X, status=ev).fit()
            out[name] = {"HR": round(float(np.exp(m.params[0])), 3), "p": float(m.pvalues[0])}
    except Exception as e:  # noqa: BLE001
        out["cox_error"] = str(e)
    return out


# ---------------------------------------------------------------- spinal cord: de novo NMF k = 2
def run_spinal(vst: pd.DataFrame, out: Path, n_null: int, ref: pd.DataFrame, rng) -> dict:
    from sklearn.decomposition import NMF
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    cs = cell_scores(vst, spinal=True)
    F = cs.values

    def nmf2(genes):
        X = vst.loc[genes].values
        X = X - X.min(axis=1, keepdims=True)
        H = NMF(2, init="nndsvda", max_iter=500, random_state=0).fit(X.T).transform(X.T)
        return H.argmax(1)

    def metrics(lab):
        if np.bincount(lab, minlength=2).min() < 5:
            return np.nan, np.nan
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
        acc = cross_val_score(LogisticRegression(max_iter=2000), stats.zscore(F, axis=0), lab, cv=cv,
                              scoring="balanced_accuracy").mean()
        Z = zrows(vst.loc[top]).values.T
        D = np.column_stack([np.ones(len(lab)), F])
        fit = D @ np.linalg.lstsq(D, Z, rcond=None)[0]
        btw = lambda A: sum((lab == u).sum() * ((A[lab == u].mean(0) - A.mean(0)) ** 2).sum() for u in (0, 1))
        return float(acc), float(btw(fit) / btw(Z))

    var = vst.var(axis=1)
    top = var.sort_values(ascending=False).index[:2000]
    lab = nmf2(top)
    if cs.loc[lab == 1, "astrocyte"].mean() + cs.loc[lab == 1, "microglia"].mean() < \
            cs.loc[lab == 0, "astrocyte"].mean() + cs.loc[lab == 0, "microglia"].mean():
        lab = 1 - lab  # 1 = glia-high cluster ("ALS-Glia-cord")
    acc, share = metrics(lab)
    st = strata(vst, ref)
    pool = vst.index.difference(list(marker_genes()))
    by = {k: pool[st.loc[pool].values == k] for k in st.loc[pool].unique()}
    tst = st.loc[top]
    nulls = []
    for _ in range(n_null):
        pick = []
        for k, cnt in tst.value_counts().items():
            src = by.get(k, pool)
            pick += list(rng.choice(src, cnt, replace=cnt > len(src)))
        lb = nmf2(pd.Index(pick))
        nulls.append(metrics(lb))
    nulls = pd.DataFrame(nulls, columns=["acc", "share"])
    nulls.to_csv(out / "T6_null.csv", index=False)
    pd.DataFrame({"nmf_cluster": lab}, index=vst.columns).join(cs).to_csv(out / "spinal_clusters_scores.csv")
    return {"n_samples": int(vst.shape[1]), "cluster_sizes": np.bincount(lab).tolist(),
            "glia_cluster_share": round(float(lab.mean()), 3),
            "cell_scores_by_cluster": cs.groupby(lab).mean().round(3).to_dict("index"),
            "balanced_acc_from_cell_scores": round(acc, 3), "between_share_explained": round(share, 3),
            "null_acc_median": round(float(nulls.acc.median()), 3),
            "null_share_median": round(float(nulls.share.median()), 3),
            "p_acc_lower": round(float(((nulls.acc <= acc).sum() + 1) / (len(nulls) + 1)), 4),
            "p_share_lower": round(float(((nulls.share <= share).sum() + 1) / (len(nulls) + 1)), 4)}


# ---------------------------------------------------------------- simulation (composition only)
def simulate(ref: pd.DataFrame, rng, n: int = 150) -> pd.DataFrame:
    """Pseudo-bulk from SEA-AD MTG mean profiles with Dirichlet proportions around a cortex-like mix,
    multiplicative per-gene noise (CV 0.3) and Poisson counts at 30 M reads. No disease signal."""
    base = np.array([0.35, 0.04, 0.04, 0.07, 0.17, 0.22, 0.05, 0.04, 0.02])
    P = rng.dirichlet(base * 40, size=n)
    mu = ref.values @ P.T
    mu = mu / mu.sum(0) * 3e7
    noise = rng.lognormal(0, 0.3, mu.shape)
    C = rng.poisson(mu * noise)
    df = pd.DataFrame(C, index=ref.index, columns=[f"sim{i}" for i in range(n)])
    return df, pd.DataFrame(P, index=df.columns, columns=ref.columns)


def read_table(p: Path) -> pd.DataFrame:
    sep = "\t" if ".tsv" in p.name or ".txt" in p.name else ","
    return pd.read_csv(p, sep=sep, index_col=0)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", type=Path)
    ap.add_argument("--meta", type=Path)
    ap.add_argument("--tissue", default="Cortex")
    ap.add_argument("--groups", default="ALS")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ref = pd.read_csv(REF, index_col=0)
    ref = ref[~ref.index.duplicated()]
    if a.simulate:
        counts, P = simulate(ref, rng)
        meta = pd.DataFrame({"donor_id": counts.columns}, index=counts.columns)
        vst = dancer.vst_like(counts)
        vst = vst[(counts >= 10).mean(axis=1) >= 0.2]
        res = run_cortex(vst, meta, a.out, a.n_null, ref, rng, a.reps)
        cp = pd.read_csv(a.out / "cortex_calls_scores.csv", index_col=0)
        res["sim_truth_neuron_fraction_by_call"] = P[NEURONAL].sum(axis=1).groupby(cp["subtype"]).mean().round(3).to_dict()
        res["sim_rho_logit_glia_vs_true_neuron"] = round(float(stats.spearmanr(cp["logit_glia_vs_ox"], P[NEURONAL].sum(axis=1))[0]), 3)
        res["sim_r2_logit_glia_on_true_props"] = round(r2(cp["logit_glia_vs_ox"].values, clr(P)), 3)
        res["sim_r2_logit_te_on_true_props"] = round(r2(cp["logit_te_vs_ox"].values, clr(P)), 3)
    else:
        counts = read_table(a.counts)
        meta = read_table(a.meta)
        sel = meta[meta["tissue"].astype(str).str.contains(a.tissue, case=False)
                   & meta["group"].astype(str).isin(a.groups.split(","))]
        counts = counts[counts.columns.intersection(sel.index)]
        counts = counts[~counts.index.duplicated()]
        vst = dancer.vst_like(counts)
        vst = vst[(counts >= 10).mean(axis=1) >= 0.2]
        meta = sel.loc[counts.columns]
        if "spinal" in a.tissue.lower():
            res = run_spinal(vst, a.out, a.n_null, ref, rng)
        else:
            res = run_cortex(vst, meta, a.out, a.n_null, ref, rng, a.reps)
    (a.out / "report.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
