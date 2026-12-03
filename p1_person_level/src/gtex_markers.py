"""Do the marker genes of the SEA-AD axis mark the same axis in GTEx? (exploratory; added after gtex_axis.py)

Question: in SEA-AD the consensus response went with low CIRBP and RBM3, high heat-shock and osmotic genes
  and low oxidative phosphorylation (systemic_state.py). Does the signature score show the same pattern in
  GTEx brain, and are the single marker genes shared between the brain and other organs of a donor?
Method: the signature score is recomputed without any gene that belongs to a marker set. Marker value of a
  sample = mean standardized residual of the member genes; donor value = mean over the 13 brain tissues.
  Reported: Spearman correlation of each marker with the signature score (GTEx) next to its correlation with
  the response (SEA-AD), share of the signature score explained by the four markers, correlations among
  single genes, and for single genes the correlation between the brain value and each non-brain tissue.
Inputs: GTEx arrays (P1_GTEX, P1_GTEX_BODY), gtex/gtex_signature.csv, systemic_state/systemic_state.json.
Output: gtex/gtex_markers.json, gtex_marker_fingerprint.csv.
"""
import os, json
import numpy as np, pandas as pd
import common as cm
import gtex_axis as ga
from gtex_prepare import TISSUES, BODY
from gtex_body import GB
from systemic_state import SETS
from programs import GMT

SINGLE = ["CIRBP", "RBM3", "HSPH1", "HSPA1A", "DNAJB1", "HSP90AA1", "FKBP5", "SLC5A3", "PER1", "PER3", "NR1D2", "DBP", "TEF", "ARNTL", "NPAS2"]

if __name__ == "__main__":
    out = f"{cm.OUT}/gtex"; res = {}
    hall = {l.split("\t")[0].replace("HALLMARK_", ""): l.strip().split("\t")[2:] for l in open(GMT)}
    sets = dict(SETS); sets["oxidative_phosphorylation"] = hall["OXIDATIVE_PHOSPHORYLATION"]; sets["hypoxia"] = hall["HYPOXIA"]
    G = pd.read_csv(f"{ga.GT}/genes.csv").set_index("symbol"); pc = [c for c in G.columns if c.startswith("pass_")]; Go = pd.read_csv(f"{GB}/genes.csv").set_index("symbol")
    sig = pd.read_csv(f"{out}/gtex_signature.csv"); allm = sorted(set(sum(sets.values(), [])))
    mg = [x for x in allm if x in G.index and G.loc[x, pc].all()]; ks = sig[~sig.gene.isin(allm)]
    res["signature_genes_removed_as_markers"] = sorted(set(sig.gene) & set(allm))
    genes = list(ks.gene) + mg; E, T = ga.load(list(TISSUES), genes); col = pd.Series(np.arange(len(genes)), index=genes)
    dm = lambda v, T: pd.Series(ga.tissue_z(v, T.tissue), index=T.donor.values).groupby(level=0).mean()
    S = dm(ga.score(E, col.reindex(ks.gene[ks.side == "positive"]).values, col.reindex(ks.gene[ks.side == "negative"]).values), T)
    sea = json.load(open(f"{cm.OUT}/systemic_state/systemic_state.json")); rows = []; M = {}
    for k, gs in sets.items():
        idx = col.reindex([x for x in gs if x in mg]).values.astype(int)
        if len(idx) < (1 if k in ("CIRBP", "RBM3") else 3): continue
        v = E[:, idx].mean(1); M[k] = dm(v, T); st, _ = ga.donor_stats(v, T, None)
        rows.append({"set": k, "genes_gtex": int(len(idx)), "gtex_spearman_with_signature_score": float(S.corr(M[k], method="spearman")), "gtex_icc": st["icc"],
                     "gtex_d_slow_vs_fast": st["slow_vs_fast"]["d"], "sea_ad_spearman_with_response": sea[k]["spearman_consensus_with_R"], "sea_ad_icc": sea[k]["icc_core_median"]})
    F = pd.DataFrame(rows); F.to_csv(f"{out}/gtex_marker_fingerprint.csv", index=False)
    four = ["CIRBP", "heat_shock", "osmotic", "glucocorticoid"]; Mf = pd.DataFrame({k: M[k] for k in four}); y = S.reindex(Mf.index).values
    X = np.column_stack([np.ones(len(Mf)), Mf.values]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    res["fingerprint"] = {"table": F.round(3).to_dict(orient="records"), "pearson_over_sets": float(F.gtex_spearman_with_signature_score.corr(F.sea_ad_spearman_with_response)),
                          "spearman_over_sets": float(F.gtex_spearman_with_signature_score.corr(F.sea_ad_spearman_with_response, method="spearman")),
                          "r2_of_signature_score_on_four_markers": float(1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()), "n_donors": int(len(Mf)),
                          "r2_on_cirbp_alone": float(S.corr(M["CIRBP"]) ** 2)}
    # single genes: brain donor value against each non-brain tissue; correlations among genes in brain
    sg = [x for x in SINGLE if x in G.index and G.loc[x, pc].all() and x in Go.index]; Es, Ts = ga.load(list(TISSUES), sg); B = pd.DataFrame({k: dm(Es[:, j], Ts) for j, k in enumerate(sg)})
    cross = {}
    for t in BODY:
        gt = [x for x in sg if bool(Go.at[x, "pass_" + t])]; Et, Tt = ga.load([t], gt, (), "nonmt", GB)
        cross[t] = {k: float(pd.concat([B[k], pd.Series(Et[:, j], index=Tt.donor.values).rename("t")], axis=1).dropna().corr(method="spearman").iloc[0, 1]) for j, k in enumerate(gt)}
    C = pd.DataFrame(cross).T
    res["single_genes"] = {"brain_vs_other_tissue_spearman": C.round(3).to_dict(), "median_over_tissues": C.median().round(3).to_dict(),
                           "brain_donor_level_correlations": B.corr(method="spearman").round(3).to_dict()}
    json.dump(res, open(f"{out}/gtex_markers.json", "w"), indent=1)
    print(F.round(2).to_string()); print({k: v for k, v in res["fingerprint"].items() if k != "table"}); print(C.round(2).to_string()); print(C.median().round(2).to_dict())
    print(B[["CIRBP", "RBM3", "HSPH1", "HSPA1A", "DNAJB1", "FKBP5", "PER1", "DBP", "ARNTL"]].corr(method="spearman").round(2).to_string())
