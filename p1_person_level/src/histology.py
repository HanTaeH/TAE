"""Histology (plan section 5.6).

Question: does the transcriptional response of a cell class, beyond local amyloid and tau, go with the
  tissue-level reaction of that class measured on sections of the same region?
Method: in MTG and in DFC, partial Spearman correlation given local AT8, 6E10, age, sex and PMI between
  astrocyte deviation and log GFAP area, microglia-PVM deviation and log Iba1 area, and mean neuronal
  deviation and log NeuN density. Freedman-Lane p, Holm correction over the six tests.
Inputs: sample_scores.csv of the main response run, local pathology table.
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    out = f"{cm.OUT}/histology"; os.makedirs(out, exist_ok=True)
    long = pd.read_csv(f"{cm.OUT}/{tag}/sample_scores.csv"); loc = cm.load_local().set_index(["donor", "region"]); don = cm.load_donors()
    neur = [c for c in long.subclass.unique() if cm.CLASS.get(c) in ("excitatory", "inhibitory")]
    pairs = [("astrocyte", ["Astrocyte"], "gfap"), ("microglia-PVM", ["Immune"], "iba1"), ("neurons", neur, "neun")]
    rows = []
    for reg in ("MTG", "DFC", "MEC"):
        for name, subs, meas in pairs:
            for val in ("D", "S_T"):
                d = long[(long.region == reg) & long.subclass.isin(subs)].dropna(subset=[val]).groupby("donor")[val].mean().rename("x").to_frame()
                l = loc.xs(reg, level="region")
                d = d.join(l[[meas, "at8", "a6e10"]]).join(don[["age", "female", "PMI"]]).dropna()
                cov = ["at8", "a6e10", "age", "female", "PMI"]
                r, p = cm.freedman_lane(d.x.values, d[meas].values, d[cov].values, nperm=10000)
                r0 = cm.partial_spearman(d.x.values, d[meas].values, None)
                rows.append({"region": reg, "class": name, "histology": meas, "score": val, "n": len(d), "spearman": r0, "partial_spearman": r, "p": p})
    t = pd.DataFrame(rows)
    pri = (t.score == "D") & t.region.isin(["MTG", "DFC"])
    o = t[pri].sort_values("p"); m = len(o); holm = np.maximum.accumulate([min(1, (m - i) * p) for i, p in enumerate(o.p)])
    t["p_holm"] = np.nan; t.loc[o.index, "p_holm"] = holm
    t.to_csv(f"{out}/histology.csv", index=False)
    print(t.round(4).to_string())
