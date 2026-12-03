"""Aggregate SEA-AD multiregion pseudobulk objects to donor x region units per subclass.

Question: none (data preparation for every analysis of the plan).
Method: rows of the released objects are region x supertype x library. For each subclass the script
  (1) sums counts over supertypes and libraries of the main chemistry of each region  -> counts_<c>.npy
  (2) keeps nuclei numbers per donor x region x supertype                              -> supertypes_<c>.csv
  (3) builds a supertype-standardized profile: supertype CPM profiles of a sample are averaged with the
      reference supertype proportions of the region (mean over donors), using supertypes with >= 10
      nuclei in the sample and renormalizing the weights                               -> stdcpm_<c>.npy
  (4) sums counts of the second chemistry where a region has one (replicate set)        -> rep_counts_<c>.npy
Inputs: P1_RAW (folder with pb_<Subclass>.h5ad), output P1_AGG. Files are read in backed mode by chunks.
"""
import os, sys, glob
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

RAW = os.environ.get("P1_RAW", "seaad_multi"); AGG = os.environ.get("P1_AGG", "p1/agg")
os.makedirs(AGG, exist_ok=True)
MAIN = {"MTG": "10Xv3.1", "DFC": "10Xv3.1", "MEC": "10Xv3.1", "V1C": "10xV3.1_HT", "ITG": "10xV3.1_HT", "STG": "10xV3.1_HT",
        "AnG": "10xMulti", "FI": "10xMulti", "HIP": "10xMulti", "LEC": "10xMulti"}
MIN_ST = 10
LIBQC = ["GEX_Median_genes_per_cell", "GEX_Median_UMI_counts_per_cell", "GEX_Reads_mapped_confidently_to_intronic_regions",
         "GEX_Fraction_of_transcriptomic_reads_in_cells", "GEX_Percent_duplicates", "percent_cdna_longer_than_400bp", "pcr_cycles",
         "NeuN positive fraction on FANS"]
DONOR = ["Sex", "Age at Death", "PMI", "Fresh Brain Weight", "Brain pH", "RIN", "Overall AD neuropathological Change", "Thal", "Braak",
         "CERAD score", "Overall CAA Score", "Highest Lewy Body Disease", "Total Microinfarcts (not observed grossly)", "Atherosclerosis",
         "Arteriolosclerosis", "LATE", "Cognitive Status", "Last CASI Score", "Interval from last CASI in months", "Last MMSE Score",
         "Interval from last MMSE in months", "Last MOCA Score", "Interval from last MOCA in months", "APOE Genotype", "Years of education",
         "Primary Study Name", "Severely Affected Donor"]


def accumulate(a, rows, codes, ngroups, chunk=500):
    """Sum X[rows] into ngroups rows according to codes (same length as rows)."""
    out = np.zeros((ngroups, a.shape[1]), dtype=np.float32)
    order = np.argsort(rows); rows = rows[order]; codes = codes[order]
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        X = a.X[r]
        X = np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X)
        np.add.at(out, codes[s:s + chunk], X.astype(np.float32))
    return out


def run(f, tables):
    c = os.path.basename(f)[3:-5]
    a = ad.read_h5ad(f, backed="r"); o = a.obs
    reg = o["Brain Region"].astype(str).values; meth = o["method"].astype(str).values
    don = o["Donor ID"].astype(str).values; st = o["Supertype"].astype(str).values
    nn = o["Number of nuclei"].values.astype(float); lib = o["library_prep"].astype(str).values
    main = np.array([MAIN[r] == m for r, m in zip(reg, meth)])
    date = pd.Series(lib).str.extract(r"_(\d{6})_")[0].values
    # ---- main chemistry, donor x region x supertype
    rows = np.where(main)[0]
    key3 = pd.Series(don[rows]) + "|" + reg[rows] + "|" + st[rows]
    c3, u3 = pd.factorize(key3)
    C3 = accumulate(a, rows, c3, len(u3))
    n3 = np.bincount(c3, weights=nn[rows], minlength=len(u3))
    t3 = pd.DataFrame({"donor": [u.split("|")[0] for u in u3], "region": [u.split("|")[1] for u in u3],
                       "supertype": [u.split("|")[2] for u in u3], "n_nuclei": n3})
    t3.insert(0, "subclass", c)
    t3.to_csv(f"{AGG}/supertypes_{c}.csv", index=False)
    key2 = t3.donor + "|" + t3.region
    c2, u2 = pd.factorize(key2)
    G = sp.csr_matrix((np.ones(len(c2), dtype=np.float32), (c2, np.arange(len(c2)))), shape=(len(u2), len(c2)))
    C = np.asarray(G @ C3, dtype=np.float32)
    n2 = np.bincount(c2, weights=n3, minlength=len(u2))
    g = pd.DataFrame({"subclass": c, "donor": [u.split("|")[0] for u in u2], "region": [u.split("|")[1] for u in u2], "n_nuclei": n2})
    lk = pd.Series(don[rows]) + "|" + reg[rows]
    ldf = pd.DataFrame({"k": lk.values, "lib": lib[rows], "date": date[rows]})
    g["n_lib"] = ldf.groupby("k")["lib"].nunique().reindex(u2).values
    g["date"] = ldf.groupby("k")["date"].min().reindex(u2).values
    g["total_counts"] = C.sum(1); g["n_genes"] = (C > 0).sum(1)
    # ---- supertype-standardized CPM
    prop = t3.assign(k=key2.values).pivot_table(index="k", columns="supertype", values="n_nuclei", aggfunc="sum", fill_value=0.0)
    prop = prop.reindex(u2)
    tot = prop.sum(1)
    ref = {}
    for r in g.region.unique():
        sel = (g.region.values == r) & (tot.values >= 50)
        if sel.sum() >= 5:
            ref[r] = prop[sel].div(tot[sel], axis=0).mean(axis=0)
    S = np.full(C.shape, np.nan, dtype=np.float32); cov = np.full(len(u2), np.nan)
    stn = list(prop.columns); idx3 = {(d, r, s): i for i, (d, r, s) in enumerate(zip(t3.donor, t3.region, t3.supertype))}
    for i, (d, r) in enumerate(zip(g.donor, g.region)):
        if r not in ref: continue
        w = ref[r]; acc = np.zeros(C.shape[1], dtype=np.float64); wsum = 0.0
        for s in stn:
            j = idx3.get((d, r, s))
            if j is None or n3[j] < MIN_ST or w[s] <= 0: continue
            tc = C3[j].sum()
            if tc <= 0: continue
            acc += w[s] * (C3[j] / tc * 1e6); wsum += w[s]
        if wsum > 0:
            S[i] = (acc / wsum).astype(np.float32); cov[i] = wsum
    g["st_weight_covered"] = cov
    np.save(f"{AGG}/counts_{c}.npy", C); np.save(f"{AGG}/stdcpm_{c}.npy", S)
    g.to_csv(f"{AGG}/groups_{c}.csv", index=False)
    del C3, S
    # ---- replicate chemistry
    rrows = np.where(~main)[0]
    if len(rrows):
        keyr = pd.Series(don[rrows]) + "|" + reg[rrows]
        cr, ur = pd.factorize(keyr)
        Cr = accumulate(a, rrows, cr, len(ur))
        gr = pd.DataFrame({"subclass": c, "donor": [u.split("|")[0] for u in ur], "region": [u.split("|")[1] for u in ur],
                           "n_nuclei": np.bincount(cr, weights=nn[rrows], minlength=len(ur)), "method": pd.Series(meth[rrows]).groupby(cr).first().values})
        gr["total_counts"] = Cr.sum(1); gr["n_genes"] = (Cr > 0).sum(1)
        np.save(f"{AGG}/rep_counts_{c}.npy", Cr); gr.to_csv(f"{AGG}/rep_groups_{c}.csv", index=False)
    if tables:
        pd.Series(a.var_names).to_csv(f"{AGG}/genes.csv", index=False, header=False)
        od = o.copy(); od["donor"] = don
        od.drop_duplicates("donor").set_index("donor")[DONOR].to_csv(f"{AGG}/donors.csv")
        ol = o.copy(); ol["donor"] = don; ol["region"] = reg; ol["main"] = main; ol["date"] = date
        ol = ol.drop_duplicates("library_prep")
        q = ol.groupby(["donor", "region", "main"])[LIBQC].mean().reset_index()
        q["n_lib"] = ol.groupby(["donor", "region", "main"]).size().values
        q.to_csv(f"{AGG}/libqc.csv", index=False)
    print(c, "main", C.shape, "rep", (Cr.shape if len(rrows) else None), "supertypes", len(stn), flush=True)


if __name__ == "__main__":
    want = sys.argv[1:]
    for f in sorted(glob.glob(os.path.join(RAW, "pb_*.h5ad"))):
        c = os.path.basename(f)[3:-5]
        if want and c not in want: continue
        if os.path.exists(f"{AGG}/groups_{c}.csv") and not want: continue
        run(f, c == "Astrocyte")   # donor and library tables come from the astrocyte object, which covers every library
