"""What does the DANCer network read? Cell-type identity of its WGCNA modules and the training-set logits.

Uses only files released with DANCer (no expression data needed):
  1. Each of the 40 modules is annotated by the SEA-AD MTG reference (same as D1): share of module genes that
     are neuron-enriched (log2 neuron/glia max > 1), glia-enriched (< -1), and the top cell class by mean
     z-scored reference profile; also the share of TE features.
  2. On the 176 stored training eigengenes (NYGC cortex, the samples whose NMF labels trained the network):
     - occlusion importance: set one eigengene to 0 (its mean) and count changed calls;
     - R^2 of the two logits (Glia vs Ox, TE vs Ox) from the eigengenes of the cell-type modules only
       (top neuron, astrocyte, microglia, oligodendrocyte, OPC, vascular module), compared with the R^2 from
       six randomly chosen non-cell-type modules (1,000 draws).
Output: /mnt/project-files/als-results/training_composition/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dancer  # noqa: E402

REF = Path("/mnt/project-files/d1-data/seaad/seaad_mtg_reference.csv.gz")
OUT = Path("/mnt/project-files/als-results/training_composition")
NEURONAL = ["Exc", "Inh_SST", "Inh_PVALB", "Inh_other"]
CLASS_OF = {"Exc": "neuron", "Inh_SST": "neuron", "Inh_PVALB": "neuron", "Inh_other": "neuron", "Astro": "astrocyte",
            "Oligo": "oligodendrocyte", "OPC": "OPC", "Micro": "microglia", "Vascular": "vascular"}


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261130)
    m = dancer.load_model()
    gc = m["genes"]
    ref = pd.read_csv(REF, index_col=0)
    ref = ref[~ref.index.duplicated()]
    logr = np.log2(ref + 0.01)
    zref = logr.sub(logr.mean(axis=1), axis=0).div(logr.std(axis=1) + 1e-9, axis=0)
    ratio = np.log2((ref[NEURONAL].max(axis=1) + 0.1) / (ref.drop(columns=NEURONAL).max(axis=1) + 0.1))
    expressed = ref.max(axis=1) > 0.1
    rows = []
    for col in sorted(gc.unique()):
        gs = gc.index[gc.values == col]
        inref = gs.intersection(ref.index[expressed])
        prof = zref.loc[inref].mean()
        top = prof.idxmax()
        rows.append({"module": "ME" + col, "n_features": len(gs), "n_te": int(gs.str.contains(":").sum()),
                     "n_in_reference": len(inref), "neuron_enriched": round(float((ratio[inref] > 1).mean()), 3),
                     "glia_enriched": round(float((ratio[inref] < -1).mean()), 3),
                     "top_celltype": top, "top_class": CLASS_OF[top], "top_z": round(float(prof.max()), 3),
                     **{"z_" + k: round(float(v), 3) for k, v in prof.items()}})
    ann = pd.DataFrame(rows).set_index("module")

    me = m["me_train"]
    pred = dancer.predict(me, m)
    base = pred["subtype"].values
    imp = {}
    for c in me.columns:
        x = me.copy()
        x[c] = 0.0
        imp[c] = int((dancer.predict(x, m)["subtype"].values != base).sum())
    ann.loc["MEviolet", "used_by_network"] = False
    ann["used_by_network"] = ann.index != "MEviolet"
    ann["occlusion_changed_calls"] = pd.Series(imp)
    for lg in ("logit_glia_vs_ox", "logit_te_vs_ox"):
        ann["rho_" + lg] = [round(float(pd.Series(me[c]).corr(pred[lg], method="spearman")), 3) if c in me else np.nan
                            for c in ann.index]
    ann = ann.sort_values("occlusion_changed_calls", ascending=False)
    ann.to_csv(OUT / "dancer_module_annotation.csv")

    # cell-type modules: strongest module (by top_z, >= 30 reference genes) for each cell class
    cand = ann[(ann.n_in_reference >= 30) & ann.used_by_network & (ann.top_z > 0.5)]
    ct_mods = cand.sort_values("top_z", ascending=False).groupby("top_class").head(1)
    other = [c for c in me.columns if c not in ct_mods.index and c != "MEgrey"]
    res = {"class_counts": pred["subtype"].value_counts().to_dict(),
           "mean_max_prob": round(float(pred.filter(like="p_").max(axis=1).mean()), 3),
           "celltype_modules": ct_mods[["top_class", "top_celltype", "top_z", "n_features"]].to_dict("index")}
    for lg in ("logit_glia_vs_ox", "logit_te_vs_ox"):
        y = pred[lg].values
        obs = r2(y, me[ct_mods.index].values)
        null = np.array([r2(y, me[rng.choice(other, len(ct_mods), replace=False)].values) for _ in range(1000)])
        res[lg] = {"r2_celltype_modules": round(float(obs), 3), "r2_random_modules_median": round(float(np.median(null)), 3),
                   "r2_random_q95": round(float(np.quantile(null, .95)), 3),
                   "p_empirical": round(float(((null >= obs).sum() + 1) / 1001), 4),
                   "r2_all_39": round(float(r2(y, me.values)), 3)}
    # classification from cell-type modules alone (multinomial via nearest centroid, leave-one-out)
    X = me[ct_mods.index].values
    lab = pred["subtype"].values
    hits = 0
    for i in range(len(lab)):
        mask = np.arange(len(lab)) != i
        cents = {c: X[mask & (lab == c)].mean(0) for c in np.unique(lab)}
        sd = X[mask].std(0)
        hits += min(cents, key=lambda c: (((X[i] - cents[c]) / sd) ** 2).sum()) == lab[i]
    res["loo_nearest_centroid_accuracy_celltype_modules"] = round(hits / len(lab), 3)
    pred.to_csv(OUT / "dancer_training_predictions.csv")
    (OUT / "training_composition_report.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    print(ann.head(12)[["n_features", "n_te", "top_class", "top_z", "neuron_enriched", "glia_enriched",
                        "occlusion_changed_calls", "rho_logit_glia_vs_ox", "rho_logit_te_vs_ox"]].to_string())


if __name__ == "__main__":
    main()
