"""Does the person-level axis follow the time of day? (exploratory; GTEX_CHECK_PLAN.md, addendum)

Question: in GTEx the heat-shock genes follow a daily rhythm that is strongest in brain (Talamanca et al.
  2023). Is the person-level axis of this study the time of day at death, the state before death, or both?
Method (T1): the internal time of a donor is estimated from tissues other than the brain. Reference genes
  REF (clock genes; no heat-shock or cold-inducible gene), tissues PH_T (non-brain, without whole blood),
  expression as in gtex_axis.load. Plane = principal components 1 and 2 of the reference genes over the
  pooled samples of fast deaths (Hardy 1, 2); all samples projected, each component scaled to unit variance
  among the fast deaths. Direction: NR1D1 peaks less than half a cycle before PER2. Origin: peak of ARNTL.
  Donor vector = mean of the sample vectors over the tissues of the donor (at least two); its angle is the
  phase. Checks without the axis: (a) order of the genes along the cycle, (b) agreement of a tissue with the
  other tissues of the donor against donors shuffled within tissue, (c) split-half agreement (reliability),
  (d) ring or blob (share of donor vectors within half the root-mean-square length; 22% for a normal cloud).
Method (T2): donor score of the SEA-AD signature in GTEx brain (13 tissues, as gtex_axis.py), and CIRBP,
  RBM3 and the heat-shock set. Share of the variance of the score explained by the first harmonic of the
  donor phase, by death class; permutation p (phase shuffled among the donors of the class); the same share
  for random signatures matched by expression; rough correction for the error of the phase (share divided
  by the square root of the split-half agreement). Spread: ratio of the standard deviations slow over fast
  before and after the harmonic fitted in the fast deaths is removed.
Added after the first run (not in the addendum; keys 'variants', 'brain_own_clock', 'by_tissue' and the last one below): the main
  share with other ways to estimate the phase (plane from all samples, values centred per sample, unit
  vectors, PER1 added, at least three tissues, one tissue alone); a phase from the clock genes of the brain
  itself and its agreement with the phase from the other organs; and the heat-shock set and the signature
  tissue by tissue against the donor phase (for a tissue that enters the phase, the phase from the donor's
  other tissues), to compare with the published statement that the heat-shock rhythm is strongest in brain;
  and the daily share of three readouts of the axis (CIRBP and RBM3, the signature, the heat-shock set) after
  one of the others is removed (key 'daily_part_after_adjustment_fast').
Added when the result was written up (key 'brain_clock_genes_against_phase_fast'): the clock genes of the
  brain, gene by gene, against the phase from the other organs in the fast deaths, to see whether the
  estimated phase behaves as a time in the brain as well (see the comment in the code).
Inputs: GTEx arrays (P1_GTEX, P1_GTEX_BODY), programs/gene_correlation_with_response.csv.gz,
  gtex/gtex_body_scores.csv.
Outputs: gtex/gtex_daytime.json, gtex_daytime_donors.csv, gtex_daytime_genes.csv, gtex_daytime_tissues.csv.
"""
import json
import numpy as np, pandas as pd
import common as cm
import gtex_axis as ga
from gtex_prepare import TISSUES, BODY
from gtex_body import GB
from programs import HSP

REF = ["ARNTL", "NPAS2", "NR1D1", "NR1D2", "DBP", "TEF", "CIART", "PER2", "PER3", "CRY1", "CRY2"]
PH_T = [t for t in BODY if t != "whole_blood"]
CLASS = {"fast": [1, 2], "intermediate": [3], "slow": [4], "ventilator": [0]}
NPERM = 10000; NRAND = 1000; TWO_PI = 2 * np.pi


def hours(a):
    """Angle as hours after the ARNTL peak (0 to 24)."""
    return (np.asarray(a) % TWO_PI) / TWO_PI * 24


def gene_peak(X, P, m):
    """Angle of the plane at which each gene is highest, and the share of its variance in the plane (rows m)."""
    A = np.column_stack([np.ones(int(m.sum())), P[m]]); b = np.linalg.lstsq(A, X[m], rcond=None)[0]
    r2 = 1 - ((X[m] - A @ b) ** 2).sum(0) / ((X[m] - X[m].mean(0)) ** 2).sum(0)
    return np.arctan2(b[2], b[1]), r2


def plane(X, fast, names=REF):
    """Clock plane from the fast deaths: scores of all samples (unit variance among fast deaths), oriented
    (NR1D1 less than half a cycle before PER2) and rotated (ARNTL peak at angle 0)."""
    mu = X[fast].mean(0); _, s, Vt = np.linalg.svd(X[fast] - mu, full_matrices=False)
    P = (X - mu) @ Vt[:2].T; P = P / P[fast].std(0, ddof=1); gi = {g: i for i, g in enumerate(names)}
    ph, _ = gene_peak(X, P, fast)
    if not 0 < (ph[gi["PER2"]] - ph[gi["NR1D1"]]) % TWO_PI < np.pi: P[:, 1] *= -1; ph, _ = gene_peak(X, P, fast)
    a = -ph[gi["ARNTL"]]; R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); P = P @ R.T
    return P, Vt[:3], s ** 2 / (s ** 2).sum()


def donor_vectors(D, min_t=2):
    g = D.groupby("donor"); V = g[["x", "y"]].mean(); V["n_tissues"] = g.size(); V["hardy"] = g.hardy.first()
    V = V[V.n_tissues >= min_t].copy(); V["phase"] = np.arctan2(V.y, V.x); V["length"] = np.hypot(V.x, V.y)
    return V


def loo(D):
    """Phase of each sample and phase from the other tissues of the same donor."""
    S = D.groupby("donor")[["x", "y"]].transform("sum"); n = D.groupby("donor").x.transform("size").values; m = n >= 2
    return np.arctan2(D.y.values, D.x.values)[m], np.arctan2((S.y - D.y).values, (S.x - D.x).values)[m], D.tissue.values[m], D.index.values[m]


def agreement(D, rng, nperm=1000):
    """Mean cosine of (tissue phase minus phase of the donor's other tissues); null: shuffled within tissue."""
    a, b, tis, _ = loo(D); obs = float(np.cos(a - b).mean()); by = [np.where(tis == t)[0] for t in np.unique(tis)]; null = np.empty(nperm)
    for k in range(nperm):
        bp = b.copy()
        for ii in by: bp[ii] = b[rng.permutation(ii)]
        null[k] = np.cos(a - bp).mean()
    per = {t: float(np.cos(a[tis == t] - b[tis == t]).mean()) for t in np.unique(tis)}
    return {"mean_cosine": obs, "n_samples": int(len(a)), "null_mean": float(null.mean()), "null_q95": float(np.quantile(null, .95)), "null_max": float(null.max()),
            "p": float(((null >= obs).sum() + 1) / (nperm + 1)), "by_tissue": per}


def split_half(D, rng, nsplit=50, min_t=4):
    n = D.groupby("donor").x.transform("size"); d = D[(n >= min_t).values]; n = n[(n >= min_t).values]; out = []
    for _ in range(nsplit):
        rk = pd.Series(rng.random(len(d)), index=d.index).groupby(d.donor).rank(method="first"); h = (rk <= n // 2).values
        A = d[h].groupby("donor")[["x", "y"]].mean(); B = d[~h].groupby("donor")[["x", "y"]].mean()
        out.append(float(np.cos(np.arctan2(A.y, A.x) - np.arctan2(B.y, B.x)).mean()))
    return float(np.mean(out)), int(d.donor.nunique())


def harmonic(y, phi):
    """Share of the variance of y explained by cos and sin of phi, and the coefficients (intercept, cos, sin)."""
    X = np.column_stack([np.ones(len(y)), np.cos(phi), np.sin(phi)]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()), b


def harmonic_perm(y, phi, rng, nperm=NPERM):
    obs, b = harmonic(y, phi); C = np.column_stack([np.cos(phi), np.sin(phi)]); C = C - C.mean(0); Q = np.linalg.qr(C)[0]
    yc = y - y.mean(); ss = (yc ** 2).sum(); null = np.array([((Q.T @ yc[rng.permutation(len(y))]) ** 2).sum() / ss for _ in range(nperm)])
    return {"share": obs, "p_perm": float(((null >= obs - 1e-12).sum() + 1) / (nperm + 1)), "null_q95": float(np.quantile(null, .95)),
            "peak_hours_after_arntl": float(hours(np.arctan2(b[2], b[1]))), "amplitude_in_sd": float(np.hypot(b[1], b[2]) / y.std(ddof=1)), "n": int(len(y))}


def resultant(phi):
    c = np.cos(phi).mean(); s = np.sin(phi).mean(); r = float(np.hypot(c, s))
    return {"n": int(len(phi)), "mean_resultant_length": r, "mean_direction_hours": float(hours(np.arctan2(s, c))), "rayleigh_p": float(np.exp(-len(phi) * r ** 2))}


if __name__ == "__main__":
    out = f"{cm.OUT}/gtex"; rng = np.random.default_rng(cm.SEED + 26); res = {"reference_genes": REF, "phase_tissues": PH_T}
    # ---- T1: internal time from the non-brain tissues
    Gb = pd.read_csv(f"{GB}/genes.csv").set_index("symbol"); assert Gb.loc[REF, ["pass_" + t for t in PH_T]].values.all()
    X, T = ga.load(PH_T, REF, gt=GB); fast = T.hardy.isin(CLASS["fast"]).values
    P, V2, ev = plane(X, fast); D = pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "donor": T.donor.values, "tissue": T.tissue.values, "hardy": T.hardy.values})
    ph, r2 = gene_peak(X, P, fast); gt = pd.DataFrame({"gene": REF, "peak_hours_after_arntl": hours(ph), "share_of_variance_in_plane": r2, "pc1_loading": V2[0], "pc2_loading": V2[1], "pc3_loading": V2[2]})
    for t in PH_T:
        m = fast & (T.tissue.values == t); gt["peak_hours_" + t] = hours(gene_peak(X, P, m)[0])
    gt.to_csv(f"{out}/gtex_daytime_genes.csv", index=False); h = dict(zip(REF, hours(ph)))
    res["plane"] = {"samples": int(len(T)), "samples_fast": int(fast.sum()), "donors": int(T.donor.nunique()), "variance_share_pc1_to_pc4": [float(x) for x in ev[:4]],
                    "gene_peak_hours_after_arntl": {k: float(v) for k, v in h.items()},
                    "check_a_order": {"morning_genes_between_nr1d1_minus_2h_and_per2_plus_2h": {g: bool(((h[g] - (h["NR1D1"] - 2)) % 24) <= ((h["PER2"] + 2 - (h["NR1D1"] - 2)) % 24)) for g in ("NR1D2", "DBP", "CIART", "PER3", "TEF")},
                                      "cry1_after_per2_and_before_arntl": bool(h["PER2"] < h["CRY1"] < 24), "npas2_within_4h_of_arntl": bool(min(h["NPAS2"], 24 - h["NPAS2"]) <= 4)}}
    Df = D[fast]; res["check_b_agreement"] = {"fast_deaths": agreement(Df, rng), "all_donors": agreement(D, rng)}
    rf, nf = split_half(Df, rng); ra, na = split_half(D, rng); res["check_c_split_half"] = {"fast_deaths": rf, "donors_fast": nf, "all_donors": ra, "donors_all": na}
    V = donor_vectors(D); V3 = V[(V.n_tissues >= 3) & V.hardy.isin(CLASS["fast"])]; rms = float(np.sqrt((V3.length ** 2).mean()))
    res["check_d_ring"] = {"donors_fast_with_3_tissues": int(len(V3)), "share_within_half_rms_length": float((V3.length < 0.5 * rms).mean()), "expected_for_normal_cloud": float(1 - np.exp(-0.25)),
                           "samples_fast_share_within_half_rms": float((np.hypot(Df.x, Df.y) < 0.5 * np.sqrt((Df.x ** 2 + Df.y ** 2).mean())).mean())}
    res["phase_distribution_all_donors"] = {k: resultant(V.phase[V.hardy.isin(v)].values) for k, v in CLASS.items()}
    res["mean_vector_by_class"] = {k: [float(V.x[V.hardy.isin(v)].mean()), float(V.y[V.hardy.isin(v)].mean())] for k, v in CLASS.items()}
    # ---- T2: the axis in brain against the internal time
    G = pd.read_csv(f"{ga.GT}/genes.csv").set_index("symbol"); pc = [c for c in G.columns if c.startswith("pass_")]
    g = pd.read_csv(f"{cm.OUT}/programs/gene_correlation_with_response.csv.gz", index_col=0); g = g[(g.n_subclasses >= 15) & ~g.index.isin(list(cm.SEXG))]
    inG = g.index.intersection(G.index); pool = g.loc[inG][G.loc[inG, pc].all(axis=1).values]; genes = np.array(pool.index)
    mk = [x for x in ["CIRBP", "RBM3"] + HSP if x in G.index and G.loc[x, pc].all()]; allg = list(genes) + [x for x in mk if x not in set(genes)]
    E, Tb = ga.load(list(TISSUES), allg); col = pd.Series(np.arange(len(allg)), index=allg); Eg = E[:, :len(genes)]
    dm = lambda v: pd.Series(ga.tissue_z(v, Tb.tissue), index=Tb.donor.values).groupby(level=0).mean()
    order = np.argsort(pool.mean_r.values); neg = order[:100]; pos = order[-100:]
    S = pd.DataFrame({"signature": dm(ga.score(Eg, pos, neg)), "CIRBP": dm(E[:, col["CIRBP"]]), "RBM3": dm(E[:, col["RBM3"]]),
                      "heat_shock": dm(E[:, col.reindex([x for x in HSP if x in col.index]).values].mean(1))})
    res["heat_shock_genes_in_brain"] = [x for x in HSP if x in col.index]
    B = S.join(V[["phase", "length", "n_tissues", "hardy"]], how="inner"); B["phase_hours"] = hours(B.phase); B.to_csv(f"{out}/gtex_daytime_donors.csv")
    res["brain_donors_with_phase"] = int(len(B)); res["phase_distribution_brain_donors"] = {k: resultant(B.phase[B.hardy.isin(v)].values) for k, v in CLASS.items() if B.hardy.isin(v).sum() >= 5}
    dec = pd.qcut(np.log2(G.mean_tpm.reindex(genes).values + 1), 10, labels=False); bydec = {k: np.where(dec == k)[0] for k in range(10)}; sig = np.concatenate([pos, neg])
    Rnd = np.column_stack([dm(ga.score(Eg, *np.split(ga.matched_random(rng, sig, dec, bydec), 2))).reindex(B.index).values for _ in range(NRAND)])
    res["axis_against_time"] = {}
    for k, v in list(CLASS.items()) + [("all", [0, 1, 2, 3, 4])]:
        m = B.hardy.isin(v).values
        if m.sum() < 15: continue
        e = {c: harmonic_perm(B[c].values[m], B.phase.values[m], rng) for c in S.columns}
        rr = np.array([harmonic(Rnd[m, j], B.phase.values[m])[0] for j in range(NRAND)])
        e["random_signatures_share_q50_q95_max"] = [float(x) for x in np.quantile(rr, [.5, .95, 1])]; e["signature_p_random_higher"] = float(((rr >= e["signature"]["share"]).sum() + 1) / (NRAND + 1))
        m4 = m & (B.n_tissues.values >= 4)
        if m4.sum() >= 15: e["signature_donors_with_4_phase_tissues"] = harmonic_perm(B.signature.values[m4], B.phase.values[m4], rng, 2000)
        hi = m & (B.length.values >= np.median(B.length.values[m]))
        if hi.sum() >= 15: e["signature_longer_half_of_donor_vectors"] = harmonic_perm(B.signature.values[hi], B.phase.values[hi], rng, 2000)
        res["axis_against_time"][k] = e
    f = res["axis_against_time"]["fast"]; rel = np.sqrt(max(res["check_c_split_half"]["fast_deaths"], 1e-9))
    res["corrected_share_fast"] = {"split_half_agreement": res["check_c_split_half"]["fast_deaths"], "signature_4_tissues_observed": f.get("signature_donors_with_4_phase_tissues", {}).get("share"),
                                   "signature_4_tissues_corrected": (f["signature_donors_with_4_phase_tissues"]["share"] / rel) if "signature_donors_with_4_phase_tissues" in f else None,
                                   "signature_all_observed_over_same_factor": f["signature"]["share"] / rel}
    # spread slow against fast before and after the harmonic of the fast deaths is removed
    mf = B.hardy.isin(CLASS["fast"]).values; ms = B.hardy.isin(CLASS["slow"]).values; sp = {}
    for c in S.columns:
        _, b = harmonic(B[c].values[mf], B.phase.values[mf]); r = B[c].values - b[1] * np.cos(B.phase.values) - b[2] * np.sin(B.phase.values)
        _, bs = harmonic(B[c].values[ms], B.phase.values[ms]); r2s = B[c].values[ms] - bs[1] * np.cos(B.phase.values[ms]) - bs[2] * np.sin(B.phase.values[ms])
        sp[c] = {"sd_fast": float(B[c].values[mf].std(ddof=1)), "sd_slow": float(B[c].values[ms].std(ddof=1)), "ratio_before": float(B[c].values[ms].std(ddof=1) / B[c].values[mf].std(ddof=1)),
                 "ratio_after_fast_harmonic_removed": float(r[ms].std(ddof=1) / r[mf].std(ddof=1)), "ratio_after_own_harmonic_removed_in_each_class": float(r2s.std(ddof=1) / r[mf].std(ddof=1))}
    res["spread_slow_over_fast"] = sp
    # ---- added after the first run: variants of the estimate, the clock of the brain itself, tissue by tissue
    def frame(Pv, Tv):
        return pd.DataFrame({"x": Pv[:, 0], "y": Pv[:, 1], "donor": Tv.donor.values, "tissue": Tv.tissue.values, "hardy": Tv.hardy.values})

    def shares(Vv, Dv=None):
        Bv = S.join(Vv[["phase", "length", "n_tissues", "hardy"]], how="inner"); m = Bv.hardy.isin(CLASS["fast"]).values; sl = Bv.hardy.isin(CLASS["slow"]).values; e = {"brain_donors_fast": int(m.sum())}
        for c in ("signature", "CIRBP", "heat_shock"):
            r, b = harmonic(Bv[c].values[m], Bv.phase.values[m]); e[c] = {"share": r, "peak_hours_after_arntl": float(hours(np.arctan2(b[2], b[1])))}
        _, b = harmonic(Bv.signature.values[m], Bv.phase.values[m]); r = Bv.signature.values - b[1] * np.cos(Bv.phase.values) - b[2] * np.sin(Bv.phase.values)
        e["sd_ratio_slow_over_fast_after_harmonic"] = float(r[sl].std(ddof=1) / r[m].std(ddof=1))
        if Dv is not None:
            a, b2, _, _ = loo(Dv[Dv.hardy.isin(CLASS["fast"])]); e["tissue_agreement_fast"] = float(np.cos(a - b2).mean())
        return e

    var = {}; allm = np.ones(len(T), dtype=bool)
    Dv = frame(plane(X, allm)[0], T); var["plane_from_all_samples"] = shares(donor_vectors(Dv), Dv)
    Dv = frame(plane(X - X.mean(1, keepdims=True), fast)[0], T); var["centred_per_sample"] = shares(donor_vectors(Dv), Dv)
    Dv = D.copy(); r = np.hypot(Dv.x, Dv.y); Dv["x"] = Dv.x / r; Dv["y"] = Dv.y / r; var["unit_vectors"] = shares(donor_vectors(Dv), Dv)
    X1, T1 = ga.load(PH_T, REF + ["PER1"], gt=GB); Dv = frame(plane(X1, fast, REF + ["PER1"])[0], T1); var["with_per1"] = shares(donor_vectors(Dv), Dv)
    var["at_least_3_tissues"] = shares(donor_vectors(D, 3))
    for t in PH_T: var["only_" + t] = shares(donor_vectors(D[D.tissue == t], 1))
    res["variants"] = var
    # the clock genes of the brain itself (same samples as the score, so shared noise can inflate the share)
    Xb, Tc = ga.load(list(TISSUES), REF); fb = Tc.hardy.isin(CLASS["fast"]).values; Pb, _, evb = plane(Xb, fb); Db = frame(Pb, Tc); phb, r2b = gene_peak(Xb, Pb, fb); Vb = donor_vectors(Db)
    J = V[["phase", "hardy"]].join(Vb[["phase"]].rename(columns={"phase": "phase_brain"}), how="inner"); cosd = np.cos(J.phase - J.phase_brain).values; jf = J.hardy.isin(CLASS["fast"]).values
    null = np.array([np.cos(J.phase.values[jf] - rng.permutation(J.phase_brain.values[jf])).mean() for _ in range(1000)])
    res["brain_own_clock"] = {"variance_share_pc1_to_pc3": [float(x) for x in evb[:3]], "gene_peak_hours_after_arntl": dict(zip(REF, [float(x) for x in hours(phb)])),
                              "share_of_gene_variance_in_plane": dict(zip(REF, [float(x) for x in r2b])), "tissue_agreement_fast": float(np.cos(np.subtract(*loo(Db[fb])[:2])).mean()),
                              "agreement_with_phase_from_other_organs": {"fast": float(cosd[jf].mean()), "fast_null_q95": float(np.quantile(null, .95)), "fast_p": float(((null >= cosd[jf].mean()).sum() + 1) / 1001),
                                                                         "slow": float(cosd[J.hardy.isin(CLASS["slow"]).values].mean()), "n_fast": int(jf.sum())},
                              "axis_against_brain_phase": shares(Vb)}
    # tissue by tissue: heat-shock set and signature against the donor phase, fast deaths
    def without(t):
        d = D[D.tissue != t]; return donor_vectors(d).phase
    hsb = [x for x in HSP if x in Gb.index and Gb.loc[x, ["pass_" + t for t in BODY]].all()]; Eh, Th = ga.load(list(BODY), hsb, gt=GB); hs_body = Eh.mean(1)
    hs_brain = E[:, col.reindex([x for x in HSP if x in col.index]).values].mean(1); sig_brain = ga.score(Eg, pos, neg); body_sig = pd.read_csv(f"{out}/gtex_body_scores.csv", index_col=0); rows = []
    for organ, tis, Tt, hsv in (("brain", list(TISSUES), Tb, hs_brain), ("other", list(BODY), Th, hs_body)):
        for t in tis:
            phs = without(t) if t in PH_T else V.phase; ii = np.where((Tt.tissue.values == t) & Tt.hardy.isin(CLASS["fast"]).values)[0]
            phi = phs.reindex(Tt.donor.values[ii]).values; ok = ~np.isnan(phi); ii = ii[ok]; phi = phi[ok]
            if len(ii) < 30: continue
            r, b = harmonic(hsv[ii], phi); row = {"organ": organ, "tissue": t, "n_fast": int(len(ii)), "heat_shock_share": r, "heat_shock_amplitude_in_sd": float(np.hypot(b[1], b[2]) / hsv[ii].std(ddof=1)),
                                                  "heat_shock_peak_hours": float(hours(np.arctan2(b[2], b[1])))}
            sv = pd.Series(sig_brain[ii], index=Tt.donor.values[ii]) if organ == "brain" else body_sig[t].reindex(Tt.donor.values[ii])
            k = sv.notna().values
            if k.sum() >= 30:
                r, b = harmonic(sv.values[k], phi[k]); row.update({"signature_share": r, "signature_peak_hours": float(hours(np.arctan2(b[2], b[1])))})
            rows.append(row)
    W = pd.DataFrame(rows); W.to_csv(f"{out}/gtex_daytime_tissues.csv", index=False)
    res["by_tissue"] = {"heat_shock_genes_other_organs": hsb, "median_heat_shock_share": {k: float(v) for k, v in W.groupby("organ").heat_shock_share.median().items()},
                        "median_signature_share": {k: float(v) for k, v in W.groupby("organ").signature_share.median().items()}}
    # is the daily part carried by the axis as a whole? share of each readout in the fast deaths after another readout is removed
    negx = np.array([i for i in neg if genes[i] not in ("CIRBP", "RBM3")]); Bf = B[mf]; sx = dm(ga.score(Eg, pos, negx)).reindex(Bf.index).values
    rd = {"cirbp_rbm3_mean": (Bf.CIRBP + Bf.RBM3).values / 2, "signature_without_cirbp": sx, "heat_shock": Bf.heat_shock.values}; adj = {}
    for a in rd:
        adj[a] = {"share": harmonic(rd[a], Bf.phase.values)[0]}
        for b in rd:
            if a != b:
                e = harmonic_perm(cm.resid(rd[a][:, None], rd[b][:, None])[:, 0], Bf.phase.values, rng, 2000)
                adj[a]["after_removing_" + b] = {"share": e["share"], "p_perm": e["p_perm"], "null_q95": e["null_q95"], "r_between_the_two": float(np.corrcoef(rd[a], rd[b])[0, 1])}
    res["daily_part_after_adjustment_fast"] = adj; res["signature_genes_in_heat_shock_set"] = sorted(set(genes[np.concatenate([pos, neg])]) & set(HSP))
    # added when the result was written up: is the estimated phase a time for the brain too? The clock genes of
    # the brain (donor means, fast deaths) against the phase from the other organs, gene by gene, and the
    # agreement of their harmonic with the peak known from the other organs, split into the part along the
    # ARNTL axis (cosine) and the part a quarter of a cycle away (sine). A state that only shifts the clock
    # genes along the ARNTL axis cannot produce the sine part. Null: phases shuffled among the donors, all
    # genes refitted together (keeps the correlation between the genes).
    dmc = lambda v: pd.Series(ga.tissue_z(v, Tc.tissue), index=Tc.donor.values).groupby(level=0).mean()
    Cb = pd.DataFrame({x: dmc(Xb[:, i]) for i, x in enumerate(REF)}).reindex(Bf.index); assert Cb.notna().values.all()
    phf = Bf.phase.values; th = np.array([h[x] for x in REF]) / 24 * TWO_PI; lo = []
    for t in PH_T:   # like for like: each other organ against the phase from the donor's remaining organs
        pt = without(t); ii = np.where((T.tissue.values == t) & fast)[0]; phi = pt.reindex(T.donor.values[ii]).values; ok = ~np.isnan(phi)
        bq = np.linalg.lstsq(np.column_stack([np.ones(int(ok.sum())), np.cos(phi[ok]), np.sin(phi[ok])]), X[ii[ok]], rcond=None)[0]; lo.append(np.arctan2(bq[2], bq[1]))
    lo = np.array(lo); th2 = np.arctan2(np.sin(lo).mean(0), np.cos(lo).mean(0))

    def clock_against_phase(Z):
        Z = (Z - Z.mean(0)) / Z.std(0, ddof=1)
        def coef(phi):
            return np.linalg.lstsq(np.column_stack([np.ones(len(phi)), np.cos(phi), np.sin(phi)]), Z, rcond=None)[0][1:]
        conc = lambda q: np.array([(q[0] * np.cos(th)).sum(), (q[1] * np.sin(th)).sum()])
        q = coef(phf); obs = conc(q); nullc = np.array([conc(coef(rng.permutation(phf))) for _ in range(2000)])
        per = {x: {"share": harmonic(Z[:, i], phf)[0], "peak_hours_after_arntl": float(hours(np.arctan2(q[1, i], q[0, i]))), "peak_hours_in_other_organs": float(h[x]),
                   "peak_hours_in_other_organs_same_method": float(hours(th2[i])), "cos_coefficient": float(q[0, i]), "sin_coefficient": float(q[1, i])} for i, x in enumerate(REF)}
        dl = np.arctan2(q[1], q[0]) - th2; dl = np.arctan2(np.sin(dl), np.cos(dl)) / TWO_PI * 24
        return {"genes": per, "agreement_cos_part": float(obs[0]), "agreement_sin_part": float(obs[1]),
                "brain_later_than_other_organs_hours_median_min_max": [float(np.median(dl)), float(dl.min()), float(dl.max())],
                "p_cos_part": float(((nullc[:, 0] >= obs[0]).sum() + 1) / 2001), "p_sin_part": float(((nullc[:, 1] >= obs[1]).sum() + 1) / 2001),
                "null_q95_cos_sin": [float(x) for x in np.quantile(nullc, .95, axis=0)],
                "mean_cosine_brain_peak_minus_other_organs_peak": float(np.cos(np.arctan2(q[1], q[0]) - th).mean())}

    res["brain_clock_genes_against_phase_fast"] = {"n": int(len(Bf)), "as_measured": clock_against_phase(Cb.values),
                                                   "after_removing_signature_score": clock_against_phase(cm.resid(Cb.values, Bf.signature.values[:, None]))}
    # the error of the phase lowers every share by the same factor, and no true share exceeds 1: the largest
    # share of a clock gene of the brain is a lower bound of that factor, which bounds the share of the axis
    bcg = res["brain_clock_genes_against_phase_fast"]; top = max(v["share"] for v in bcg["as_measured"]["genes"].values())
    bcg["largest_gene_share"] = float(top); bcg["upper_bound_of_signature_share"] = float(res["axis_against_time"]["fast"]["signature"]["share"] / top)
    json.dump(res, open(f"{out}/gtex_daytime.json", "w"), indent=1)
    print(gt.round(2).to_string()); print(W.round(3).to_string()); print(json.dumps(res, indent=1))
