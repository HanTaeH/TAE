"""Python re-implementation of the DANCer ALS cortex subtype classifier (O'Neill et al. 2025 Cell Rep).

Source: github.com/mhammell-laboratory/DANCer (GPL-3.0, commit 5ae84a6, files DANCer_WGCNA_moduleInfo.RData and
DANCer_weights.hdf5 copied to /mnt/project-files/als-data/dancer/). The original pipeline is
    VST counts -> WGCNA::moduleEigengenes(t(vst[module genes]), moduleColors, grey = FALSE) -> drop MEviolet
    -> Dense(6, relu) -> Dense(3, softmax); class index 0 = ALS-TE, 1 = ALS-Glia, 2 = ALS-Ox.
Notes checked here:
  - `grey = FALSE` in moduleEigengenes does NOT exclude the grey module (that is `excludeGrey`), so the
    network input is the 39 eigengenes of the 40 colours minus violet, in alphabetical colour order
    (R's factor levels). With this order the stored training eigengenes (176 NYGC cortex samples) give
    TE/Glia/Ox = 42/28/106 (24/16/60%), the proportions of Tam et al. 2019; other orders give 85% Ox.
  - Eigengenes are the first left singular vector of the gene-scaled matrix (unit norm across samples),
    signed to correlate positively with the module's mean scaled expression (WGCNA align = "along average").
    Their scale therefore shrinks as 1/sqrt(n samples); the original tool does not adjust for this.
    `rescale_n=176` reproduces the training scale (sensitivity option).
  - The gene model has 25,809 features including 1,163 TEtranscripts TE families ("name:family:class").
    The original fills missing features with the minimum VST value; here missing features are dropped
    from their module (default) or filled as in the original (`fill_missing="min"`).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DANCER_DIR = Path("/mnt/project-files/als-data/dancer")
CLASSES = ["ALS-TE", "ALS-Glia", "ALS-Ox"]
N_TRAIN = 176


def load_model(d: Path = DANCER_DIR):
    import h5py
    import rdata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = rdata.conversion.convert(rdata.parser.parse_file(d / "DANCer_WGCNA_moduleInfo.RData"))
    lab = c["moduleLabels"]
    genes = np.array(lab.coords["dim_0"].values).astype(str)
    colors = np.asarray(c["moduleColors"]).astype(str)
    num2col = dict(zip(lab.values.astype(int), colors))
    me_train = c["MEs"].rename(columns={k: "ME" + num2col[int(str(k)[2:])] for k in c["MEs"].columns})
    f = h5py.File(d / "DANCer_weights.hdf5", "r")
    g = lambda k: f["model_weights/" + k][()]
    w = {"W1": g("classifier_1/classifier_1/kernel:0"), "b1": g("classifier_1/classifier_1/bias:0"),
         "W2": g("classifier_output/classifier_output/kernel:0"), "b2": g("classifier_output/classifier_output/bias:0")}
    order = sorted([x for x in me_train.columns if x != "MEviolet"])
    return {"genes": pd.Series(colors, index=genes), "weights": w, "order": order, "me_train": me_train[order]}


def predict(me: pd.DataFrame, model) -> pd.DataFrame:
    """Softmax probabilities, logits and class for eigengene table (samples x 39, any column order)."""
    w = model["weights"]
    X = me[model["order"]].values
    h = np.maximum(X @ w["W1"] + w["b1"], 0)
    z = h @ w["W2"] + w["b2"]
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    out = pd.DataFrame(p, index=me.index, columns=["p_" + c for c in CLASSES])
    for i, c in enumerate(CLASSES):
        out["z_" + c] = z[:, i]
    out["logit_glia_vs_ox"] = z[:, 1] - z[:, 2]
    out["logit_te_vs_ox"] = z[:, 0] - z[:, 2]
    out["subtype"] = np.array(CLASSES)[p.argmax(1)]
    return out


def eigengenes(vst: pd.DataFrame, gene_colors: pd.Series, fill_missing: str = "drop",
               rescale_n: int | None = None) -> pd.DataFrame:
    """WGCNA-style module eigengenes. vst: features x samples (VST/log scale). Returns samples x modules."""
    n = vst.shape[1]
    out = {}
    for col in sorted(gene_colors.unique()):
        gs = gene_colors.index[gene_colors.values == col]
        present = vst.index.intersection(gs)
        X = vst.loc[present].values.astype(float)
        if fill_missing == "min" and len(present) < len(gs):
            X = np.vstack([X, np.full((len(gs) - len(present), n), np.nanmin(vst.values))])
        sd = X.std(axis=1, ddof=1)
        X = X[sd > 0]
        if X.shape[0] == 0:
            out["ME" + col] = np.zeros(n)
            continue
        Z = (X - X.mean(1, keepdims=True)) / X.std(1, ddof=1, keepdims=True)
        u, s, vt = np.linalg.svd(Z, full_matrices=False)
        e = vt[0]
        if np.corrcoef(e, Z.mean(0))[0, 1] < 0:
            e = -e
        e = e / np.sqrt((e ** 2).sum())
        if rescale_n:
            e = e * np.sqrt(n / rescale_n)
        out["ME" + col] = e
    return pd.DataFrame(out, index=vst.columns)


def coverage(vst_index, gene_colors: pd.Series) -> pd.DataFrame:
    gc = gene_colors.to_frame("color")
    gc["present"] = gc.index.isin(vst_index)
    gc["te"] = gc.index.str.contains(":")
    return gc.groupby("color").agg(n=("present", "size"), present=("present", "sum"), te=("te", "sum"))


def vst_like(counts: pd.DataFrame) -> pd.DataFrame:
    """Stand-in for DESeq2 VST when R is unavailable: log2 of median-of-ratios normalised counts + 1."""
    c = counts.astype(float)
    pos = c[(c > 0).all(axis=1)]
    logg = np.log(pos).mean(axis=1)
    sf = np.exp((np.log(pos).sub(logg, axis=0)).median(axis=0))
    return np.log2(c.div(sf, axis=1) + 1)
