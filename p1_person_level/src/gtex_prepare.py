"""GTEx v8 tissues: read the open-access TPM files and annotations into arrays (see GTEX_CHECK_PLAN.md).

Usage: python3 -I gtex_prepare.py <dir with downloaded GTEx files> <output dir> [brain|body]
Inputs (open access, storage.googleapis.com/adult-gtex):
  gene_tpm_<tissue>.gct.gz, subj.txt (SubjectPhenotypesDS), samp.txt (SampleAttributesDS).
Outputs: genes.csv (symbol, Ensembl id, per-tissue pass flag), samples.csv, expr_<tissue>.npy (log2(TPM+1), float32).
Gene filter: TPM >= 1 in at least 20% of the samples of at least one tissue; one row per symbol (highest mean).
samples.csv also holds the sum of TPM over non-mitochondrial genes (nonmt_tpm): mitochondrial transcripts take
  17 to 85% of TPM in brain cortex, so the analysis rescales TPM to the non-mitochondrial sum (gtex_axis.load).
"""
import sys, os, gzip
import numpy as np, pandas as pd

TISSUES = {"brain_cortex": "Brain - Cortex", "brain_frontal_cortex_ba9": "Brain - Frontal Cortex (BA9)",
           "brain_anterior_cingulate_cortex_ba24": "Brain - Anterior cingulate cortex (BA24)", "brain_amygdala": "Brain - Amygdala",
           "brain_caudate_basal_ganglia": "Brain - Caudate (basal ganglia)", "brain_cerebellar_hemisphere": "Brain - Cerebellar Hemisphere",
           "brain_cerebellum": "Brain - Cerebellum", "brain_hippocampus": "Brain - Hippocampus", "brain_hypothalamus": "Brain - Hypothalamus",
           "brain_nucleus_accumbens_basal_ganglia": "Brain - Nucleus accumbens (basal ganglia)",
           "brain_putamen_basal_ganglia": "Brain - Putamen (basal ganglia)", "brain_spinal_cord_cervical_c-1": "Brain - Spinal cord (cervical c-1)",
           "brain_substantia_nigra": "Brain - Substantia nigra"}
BODY = {"pituitary": "Pituitary", "heart_left_ventricle": "Heart - Left Ventricle", "muscle_skeletal": "Muscle - Skeletal", "thyroid": "Thyroid",
        "lung": "Lung", "adipose_subcutaneous": "Adipose - Subcutaneous", "whole_blood": "Whole Blood", "nerve_tibial": "Nerve - Tibial"}
AGE_MID = {"20-29": 25.0, "30-39": 35.0, "40-49": 45.0, "50-59": 55.0, "60-69": 65.0, "70-79": 75.0}

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    tissues = BODY if len(sys.argv) > 3 and sys.argv[3] == "body" else TISSUES
    subj = pd.read_csv(f"{src}/subj.txt", sep="\t").set_index("SUBJID")
    samp = pd.read_csv(f"{src}/samp.txt", sep="\t", low_memory=False).set_index("SAMPID")
    ids = None; sym = None; rows = []; passed = []; msum = 0; n = 0
    for t, name in tissues.items():
        with gzip.open(f"{src}/gene_tpm_{t}.gct.gz", "rt") as f:
            f.readline(); f.readline()
            d = pd.read_csv(f, sep="\t")
        if ids is None: ids = d["Name"].values; sym = d["Description"].astype(str).values; mt = pd.Series(sym).str.startswith("MT-").values
        assert (d["Name"].values == ids).all()
        cols = [c for c in d.columns if c.startswith("GTEX-")]
        M = d[cols].values.astype(np.float32).T; del d
        nonmt = M[:, ~mt].sum(1)
        for s, v in zip(cols, nonmt):
            subj_id = "-".join(s.split("-")[:2])
            rows.append({"sample": s, "tissue": t, "tissue_name": name, "donor": subj_id, "hardy": subj.at[subj_id, "DTHHRDY"],
                         "age": AGE_MID[subj.at[subj_id, "AGE"]], "female": float(subj.at[subj_id, "SEX"] == 2), "rin": samp.at[s, "SMRIN"],
                         "isch": samp.at[s, "SMTSISCH"], "center": str(samp.at[s, "SMCENTER"]).split(",")[0].strip(), "freeze": samp.at[s, "SMAFRZE"],
                         "batch_isolation": samp.at[s, "SMNABTCH"], "batch_expression": samp.at[s, "SMGEBTCH"], "nonmt_tpm": float(v)})
        passed.append((M >= 1).mean(0) >= 0.2); msum = msum + M.sum(0); n += len(M)
        np.save(f"{out}/_all_{t}.npy", M); print(t, M.shape, "non-mitochondrial share of TPM, median", round(float(np.median(nonmt)) / 1e6, 3), flush=True); del M
    S = pd.DataFrame(rows); S.to_csv(f"{out}/samples.csv", index=False)
    passed = np.column_stack(passed); keep = passed.any(1) & ~mt
    G = pd.DataFrame({"symbol": sym, "ensembl": ids, "mean_tpm": msum / n, "row": np.arange(len(sym))})[keep]
    G = G.sort_values("mean_tpm", ascending=False).drop_duplicates("symbol").sort_values("row")
    for j, t in enumerate(tissues): G["pass_" + t] = passed[G.row.values, j]
    G.drop(columns="row").to_csv(f"{out}/genes.csv", index=False)
    for t in tissues:
        M = np.load(f"{out}/_all_{t}.npy"); np.save(f"{out}/expr_{t}.npy", np.log2(M[:, G.row.values] + 1).astype(np.float32)); os.remove(f"{out}/_all_{t}.npy")
    print("genes kept", len(G), "samples", len(S), "donors", S.donor.nunique())
    print(S.groupby("tissue").size().to_string())
    print(S.drop_duplicates("donor").hardy.value_counts(dropna=False).sort_index().to_string())
