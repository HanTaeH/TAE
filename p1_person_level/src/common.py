"""Shared loaders and statistics for the P1 analyses (see ANALYSIS_PLAN.md)."""
import os, glob
import numpy as np, pandas as pd

AGG = os.environ.get("P1_AGG", "p1/agg")
OUT = os.environ.get("P1_OUT", "p1/out")
QNP = os.environ.get("P1_QNP", "qnp")
CPS = os.environ.get("P1_CPS", "seaad_multi/Global_and_Local_CPS.20260105.csv")
SEED = 20261203
CORE = ["MTG", "MEC", "DFC"]
REGIONS = ["MTG", "MEC", "DFC", "HIP", "LEC", "ITG", "STG", "FI", "AnG", "V1C"]
SEXG = {"XIST", "TSIX", "RPS4Y1", "DDX3Y", "UTY", "KDM5D", "EIF1AY", "ZFY", "USP9Y", "NLGN4Y", "TXLNGY", "PCDH11Y", "PRKY", "TBL1Y",
        "TMSB4Y", "LINC00278", "TTTY14", "TTTY15", "TTTY10", "JPX", "KDM5C", "KDM6A", "ZFX", "EIF1AX", "DDX3X", "USP9X", "NLGN4X"}
CLASS = {"Astrocyte": "astrocyte", "Immune": "microglia-PVM", "Oligodendrocyte": "oligodendrocyte", "OPC": "OPC",
         "Endothelial": "vascular", "VLMC-Perivascular": "vascular",
         **{k: "excitatory" for k in ["L23-IT", "L4-IT", "L5-IT", "L6-IT", "L6-IT-Car3", "L5-ET", "L56-NP", "L6-CT", "L6b", "EC-IT", "CA2-4", "DG", "Sub-CA1"]},
         **{k: "inhibitory" for k in ["Lamp5-Lhx6", "Lamp5", "Pax6", "Sncg", "Vip", "Sst-Chodl", "Sst", "Pvalb", "Chandelier"]}}
QMEAS = {"at8": "percent AT8 positive area", "a6e10": "percent 6e10 positive area", "tdp": "percent pTDP43 positive area",
         "asyn": "percent aSyn positive area", "neun": "number of NeuN positive cells per area", "gfap": "percent GFAP positive area",
         "iba1": "percent Iba1 positive area", "at8n": "number of AT8 positive cells per area"}
QFILES = {"MTG": ("MTG", "MTG"), "DFC": ("DFC", "DFC"), "STG": ("STG", "STG"), "V1C": ("V1C-ESOC", "V1C"), "HIP": ("Hip-MEC", "HIP"),
          "MEC": ("Hip-MEC", "MEC"), "ITG": ("ITG", "ITG"), "AnG": ("AnG", "AnG"), "FI": ("FI", "FI")}
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
COV_A = ["cps_global", "age", "female", "PMI"]
COV_B = COV_A + ["cps_global_ab", "cps_global_tau", "braak", "thal", "cerad", "late", "lewy", "caa", "arterio"]
COV_C = COV_B + ["q_at8", "q_a6e10", "q_tdp", "q_asyn", "q_neun"]
COVSETS = {"A": COV_A, "B": COV_B, "C": COV_C}


def _zlog(s):
    """log10 with half of the smallest positive value as offset."""
    s = s.astype(float); pos = s[s > 0]
    off = pos.min() / 2 if len(pos) else 1e-6
    return np.log10(s + off)


def load_local():
    """Donor x region table: local CPS and quantitative neuropathology (log10 raw and within-region z)."""
    cps = pd.read_csv(CPS).rename(columns={"Donor ID": "donor", "Brain Region": "region", "CPS_Local": "cps_local",
                                           "CPS_Local_ABeta": "cps_ab", "CPS_Local_pTau": "cps_tau"})
    loc = cps[["donor", "region", "cps_local", "cps_ab", "cps_tau"]].copy()
    rows = []
    for reg, (fn, br) in QFILES.items():
        d = pd.read_csv(glob.glob(f"{QNP}/{fn}_all-values*.csv")[0])
        d = d[(d["brain region"] == br) & (d["analysis region"] == "Grey matter")]
        r = pd.DataFrame({"donor": d["Donor ID"].values, "region": reg})
        for k, col in QMEAS.items():
            r[k + "_raw"] = d[col].values if col in d else np.nan
        rows.append(r)
    q = pd.concat(rows, ignore_index=True)
    for k in QMEAS:   # one offset per measure over all regions, then z within region
        q["l" + k] = _zlog(q[k + "_raw"])
        q[k] = q.groupby("region")["l" + k].transform(lambda v: (v - v.mean()) / v.std(ddof=1) if v.notna().sum() > 5 else np.nan)
    loc = loc.merge(q, on=["donor", "region"], how="outer")
    lec = loc[loc.region == "MEC"].copy(); lec["region"] = "LEC"; lec["lec_from_mec"] = 1   # LEC has no own measurement
    loc["lec_from_mec"] = 0
    return pd.concat([loc, lec], ignore_index=True)


def load_donors():
    d = pd.read_csv(f"{AGG}/donors.csv", index_col=0)
    o = pd.DataFrame(index=d.index)
    o["age"] = d["Age at Death"].astype(float); o["female"] = (d["Sex"] == "Female").astype(float)
    o["apoe4"] = d["APOE Genotype"].astype(str).str.count("4").astype(float)
    o["PMI"] = d["PMI"].astype(float); o["ph"] = d["Brain pH"].astype(float); o["RIN"] = d["RIN"].astype(float)
    o["brain_wt"] = pd.to_numeric(d["Fresh Brain Weight"], errors="coerce"); o["educ"] = d["Years of education"].astype(float)
    o["dementia"] = (d["Cognitive Status"] == "Dementia").astype(float)
    o["braak"] = d["Braak"].astype(str).str.replace("Braak ", "").map(ROMAN).astype(float)
    o["thal"] = d["Thal"].astype(str).str.replace("Thal ", "").astype(float)
    o["cerad"] = d["CERAD score"].map({"Absent": 0, "Sparse": 1, "Moderate": 2, "Frequent": 3}).astype(float)
    o["adnc"] = d["Overall AD neuropathological Change"].map({"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3}).astype(float)
    o["late"] = d["LATE"].map({"Not Identified": 0, "LATE Stage 1": 1, "LATE Stage 2": 2, "LATE Stage 3": 3}).astype(float)
    lw = d["Highest Lewy Body Disease"].astype(str)
    o["lewy"] = np.select([lw.str.contains("Neocortical"), lw.str.contains("Limbic"), lw.str.contains("Brainstem|Amygdala")], [3.0, 2.0, 1.0], 0.0)
    o["caa"] = d["Overall CAA Score"].map({"Not identified": 0, "Mild": 1, "Moderate": 2, "Severe": 3}).astype(float)
    o["arterio"] = d["Arteriolosclerosis"].map({"Mild": 0, "Moderate": 1, "Severe": 2}).astype(float)
    o["severe"] = (d["Severely Affected Donor"] == "Y").astype(float)
    o["mmse"] = d["Last MMSE Score"].astype(float); o["mmse_int"] = d["Interval from last MMSE in months"].astype(float)
    o["casi"] = d["Last CASI Score"].astype(float); o["casi_int"] = d["Interval from last CASI in months"].astype(float)
    o["adrc"] = (d["Primary Study Name"] == "ADRC Clinical Core").astype(float)
    cps = pd.read_csv(CPS).groupby("Donor ID")[["CPS_Global", "CPS_Global_ABeta", "CPS_Global_pTau"]].first()
    o["cps_global"] = cps["CPS_Global"].reindex(o.index); o["cps_global_ab"] = cps["CPS_Global_ABeta"].reindex(o.index)
    o["cps_global_tau"] = cps["CPS_Global_pTau"].reindex(o.index)
    loc = load_local(); core = loc[loc.region.isin(CORE)]
    for k in ["at8", "a6e10", "tdp", "asyn", "neun", "gfap", "iba1"]:
        o["q_" + k] = core.groupby("donor")[k].mean().reindex(o.index)
    return o


def folds(donors, k=5):
    rng = np.random.default_rng(SEED)
    ds = np.array(sorted(donors)); f = np.empty(len(ds), dtype=int)
    f[rng.permutation(len(ds))] = np.arange(len(ds)) % k
    return pd.Series(f, index=ds)


def primary_subclasses(min_nuc=50, min_donors=60):
    """Subclasses with at least min_donors donors having >= 2 CORE samples of >= min_nuc nuclei."""
    out = []
    for f in sorted(glob.glob(f"{AGG}/groups_*.csv")):
        g = pd.read_csv(f); g = g[g.region.isin(CORE) & (g.n_nuclei >= min_nuc)]
        if (g.groupby("donor").size() >= 2).sum() >= min_donors: out.append(os.path.basename(f)[7:-4])
    return out


def load_subclass(c, min_nuc=50, min_cpm=20, kind="main", genes_keep=None):
    """Return log2(CPM+1) (samples x genes), sample table with covariates, gene names.
    kind: 'main' (main chemistry), 'std' (supertype-standardized CPM), 'rep' (second chemistry)."""
    genes = np.array(pd.read_csv(f"{AGG}/genes.csv", header=None)[0].astype(str).tolist())
    if kind == "rep":
        C = np.load(f"{AGG}/rep_counts_{c}.npy"); g = pd.read_csv(f"{AGG}/rep_groups_{c}.csv")
    else:
        C = np.load(f"{AGG}/counts_{c}.npy"); g = pd.read_csv(f"{AGG}/groups_{c}.csv")
    ok = (g.n_nuclei >= min_nuc).values
    if kind == "std":
        S = np.load(f"{AGG}/stdcpm_{c}.npy"); ok = ok & (g.st_weight_covered.fillna(0) >= 0.8).values
        cpm = S[ok]
    else:
        cpm = C[ok] / C[ok].sum(1, keepdims=True) * 1e6
    g = g[ok].reset_index(drop=True)
    if genes_keep is None:
        Cm = np.load(f"{AGG}/counts_{c}.npy"); gm = pd.read_csv(f"{AGG}/groups_{c}.csv"); okm = (gm.n_nuclei >= min_nuc).values
        cm = Cm[okm] / Cm[okm].sum(1, keepdims=True) * 1e6
        keep = (cm.mean(0) >= min_cpm) & ~np.array([x.startswith("MT-") for x in genes]) & ~np.isin(genes, list(SEXG))
    else:
        keep = np.isin(genes, genes_keep)
    L = np.log2(cpm[:, keep] + 1).astype(np.float64)
    don = load_donors(); loc = load_local().drop_duplicates(["donor", "region"]).set_index(["donor", "region"])
    for k in don.columns: g[k] = don[k].reindex(g.donor).values
    idx = pd.MultiIndex.from_arrays([g.donor, g.region])
    for k in ["cps_local", "cps_ab", "cps_tau", "at8", "a6e10", "tdp", "asyn", "neun", "gfap", "iba1"]:
        g[k] = loc[k].reindex(idx).values
    g["lognuc"] = np.log10(g.n_nuclei); g["depth"] = np.log10(g.total_counts / g.n_nuclei); g["ngenes"] = g.n_genes / 1000.0
    return L, g, genes[keep]


def supertype_pcs(c, g, npc=2):
    """First principal components of centred-log-ratio supertype proportions, computed within region."""
    t = pd.read_csv(f"{AGG}/supertypes_{c}.csv")
    w = t.pivot_table(index=["donor", "region"], columns="supertype", values="n_nuclei", aggfunc="sum", fill_value=0.0)
    w = w.reindex(pd.MultiIndex.from_arrays([g.donor, g.region])).fillna(0.0)
    P = np.full((len(g), npc), np.nan)
    if w.shape[1] < 2: return P
    X = np.log(w.values + 0.5); X = X - X.mean(1, keepdims=True)
    for r in g.region.unique():
        ii = np.where(g.region.values == r)[0]
        if len(ii) < 10: continue
        Xr = X[ii] - X[ii].mean(0)
        U, S, _ = np.linalg.svd(Xr, full_matrices=False)
        k = min(npc, int((S > 1e-8).sum()))
        P[ii, :k] = U[:, :k] * S[:k]; P[ii, k:] = 0.0
    return P


def resid(Y, Z=None):
    Z = np.ones((len(Y), 1)) if Z is None or Z.shape[1] == 0 else np.column_stack([np.ones(len(Z)), Z])
    B, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    return Y - Z @ B


def zs(R):
    s = R.std(0, ddof=1); s = np.where(s == 0, 1, s)
    return (R - R.mean(0)) / s


def region_resid(L, g, cov, min_extra=8):
    """Residualize on cov within region and standardize; regions with too few samples become NaN."""
    R = np.full(L.shape, np.nan)
    for r in g.region.unique():
        ii = np.where(g.region.values == r)[0]
        if cov:
            ok = g.loc[ii, cov].notna().all(1).values; ii = ii[ok]
        if len(ii) < len(cov) + min_extra: continue
        R[ii] = zs(resid(L[ii], g.loc[ii, cov].values.astype(float) if cov else None))
    return R


def icc_unbalanced(vals, dcodes):
    """One-way random-effects ICC(1) per column; rows are samples, dcodes the donor code of each row."""
    N = len(dcodes); D = dcodes.max() + 1
    n = np.bincount(dcodes, minlength=D).astype(float)
    S = np.zeros((D, vals.shape[1])); np.add.at(S, dcodes, vals)
    m = S / n[:, None]; gm = vals.mean(0)
    ssb = (n[:, None] * (m - gm) ** 2).sum(0); ssw = ((vals - m[dcodes]) ** 2).sum(0)
    msb = ssb / (D - 1); msw = ssw / (N - D)
    k0 = (N - (n ** 2).sum() / N) / (D - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def _rank(a):
    return pd.DataFrame(a).rank().values


def partial_spearman(x, y, Z):
    """Partial Spearman correlation of x and y given the columns of Z (rank residuals)."""
    rx = _rank(x)[:, 0]; ry = _rank(y)[:, 0]
    if Z is None or Z.shape[1] == 0:
        return float(np.corrcoef(rx, ry)[0, 1])
    rz = _rank(Z)
    ex = resid(rx[:, None], rz)[:, 0]; ey = resid(ry[:, None], rz)[:, 0]
    return float(np.corrcoef(ex, ey)[0, 1])


def freedman_lane(x, y, Z, nperm=10000, seed=SEED):
    """Two-sided permutation p for the partial Spearman correlation (Freedman-Lane on ranks)."""
    rng = np.random.default_rng(seed)
    rx = _rank(x)[:, 0]; ry = _rank(y)[:, 0]
    if Z is None or Z.shape[1] == 0:
        ex = rx - rx.mean(); ey = ry - ry.mean(); fit = np.full(len(ry), ry.mean()); Zd = np.ones((len(ry), 1))
    else:
        Zd = np.column_stack([np.ones(len(ry)), _rank(Z)])
        ex = rx - Zd @ np.linalg.lstsq(Zd, rx, rcond=None)[0]
        fit = Zd @ np.linalg.lstsq(Zd, ry, rcond=None)[0]; ey = ry - fit
    obs = np.corrcoef(ex, ey)[0, 1]
    P = np.eye(len(ry)) - Zd @ np.linalg.pinv(Zd)
    cnt = 0
    exn = ex / np.linalg.norm(ex)
    for _ in range(nperm):
        ystar = fit + rng.permutation(ey)
        e = P @ ystar
        r = exn @ e / np.linalg.norm(e)
        cnt += abs(r) >= abs(obs) - 1e-12
    return float(obs), float((cnt + 1) / (nperm + 1))


def boot_ci(fun, n, nboot=2000, seed=SEED):
    """Percentile bootstrap interval for fun(index array) over n donors."""
    rng = np.random.default_rng(seed + 1)
    v = []
    for _ in range(nboot):
        try: v.append(fun(rng.integers(0, n, n)))
        except Exception: pass
    v = np.array(v, dtype=float); v = v[np.isfinite(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def emp_p(obs, null):
    null = np.asarray(null, dtype=float); null = null[np.isfinite(null)]
    return float(((np.abs(null) >= abs(obs)).sum() + 1) / (len(null) + 1))
