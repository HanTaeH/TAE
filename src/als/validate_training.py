"""Check the Python DANCer pipeline on the classifier's own training samples.

The 176 stored training eigengenes (DANCer RData, row names HRA.xxxxx_PE_V2) are NYGC samples CGND-HRA-xxxxx that
are also in the Zenodo count matrix. Eigengenes are recomputed from our counts for exactly those samples (gene
counts only, VST-like log2 median-ratio), the network applied, and the calls compared with the calls the network
makes on the stored eigengenes (which reproduce the published Tam et al. proportions).
Also: per-module Spearman between stored and recomputed eigengenes.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dancer  # noqa: E402
from prepare_nygc import gtf_map  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("/mnt/project-files/als-results/validation_training")
OUT.mkdir(parents=True, exist_ok=True)
m = dancer.load_model()
me = m["me_train"]
hdr = pd.read_csv("/mnt/project-files/als-data/raw/count_data_NYGC_ALS_Consortium.csv.gz", nrows=0).columns[1:]
want = {}
for i in me.index:
    base = "CGND-" + i.replace(".", "-").replace("_PE_V2", "")
    hit = [h for h in hdr if h == base or h.startswith(base + "-")]
    if hit:
        want[i] = sorted(hit)[0]
c = pd.read_csv("/mnt/project-files/als-data/raw/count_data_NYGC_ALS_Consortium.csv.gz", index_col=0,
                usecols=lambda x: x == "Unnamed: 0" or x in set(want.values()))
sym = c.index.str.split(".").str[0].map(gtf_map())
c = c[sym.notna()].groupby(sym[sym.notna()]).sum()
c = c[list(want.values())]
c.columns = list(want.keys())
vst = dancer.vst_like(c)
vst = vst[(c >= 10).mean(axis=1) >= 0.2]
stored = dancer.predict(me.loc[c.columns], m)
res = {"n_matched": len(want)}
for name, kw in (("default", {}), ("rescaled_n176", {"rescale_n": dancer.N_TRAIN}), ("fill_min", {"fill_missing": "min"})):
    e = dancer.eigengenes(vst, m["genes"], **kw)
    p = dancer.predict(e, m)
    res[name] = {"kappa_vs_stored": round(float(cohen_kappa_score(stored["subtype"], p["subtype"])), 3),
                 "agreement": round(float((stored["subtype"] == p["subtype"]).mean()), 3),
                 "calls": p["subtype"].value_counts().to_dict(),
                 "crosstab": pd.crosstab(stored["subtype"], p["subtype"]).to_dict()}
    if name == "default":
        rho = {k: round(float(pd.Series(e[k].values).corr(pd.Series(me.loc[c.columns, k].values), method="spearman")), 3)
               for k in m["order"]}
        res["eigengene_rho_median"] = float(np.median(list(rho.values())))
        res["eigengene_rho_min"] = min(rho.items(), key=lambda kv: kv[1])
        pd.Series(rho).to_csv(OUT / "eigengene_rho.csv")
res["stored_calls"] = stored["subtype"].value_counts().to_dict()
(OUT / "validation.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
