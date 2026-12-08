"""Downstream-consequence test (v17, review round 12 Reviewer 2 M1-iii); plan: manuscript/downstream_plan_2026-12-08.md.

Do drug-target genes nominated from the Neff et al. (2021) subtypes (Lüleci et al., 2026, Table 2) inherit the
neuron-glia axis? For each gene in AD samples of the four independent cohorts: rho with the C-A score, partial rho
adjusted for the neuron score, and S = 1 - partial^2 / rho^2 (clipped to [0, 1]; genes with |rho| >= 0.1 only).
Set statistic: median S per cohort; pooled = sample-size-weighted mean of cohort medians.
Comparison: random Human-GEM genes matched on expression decile and |rho| decile (1,000 sets).
Secondary: SEA-AD specificity class of targets against expression-matched Human-GEM background (10,000 draws).

Usage: python downstream_targets.py --data /mnt/project-files/d1-data/raw --ref <seaad_mtg_reference.csv.gz> \
         --targets ../data_ref/luleci2026_table2_targets.tsv --gem <humangem_genes.tsv> --out ../results/downstream
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import neff_subtypes
from classifier_specificity import NEURONAL
from meta_reanalysis import INDEPENDENT, ca_score, resid_rank
from pilot_gse33000 import CELL_MARKERS, NEURON_MARKERS, SEED, zscore_rows
from validate_cohorts import cohorts

NEFF_REGULATORS = ["ATP6V1A", "SCN2A", "GABRB2", "NAPB", "SYT1", "TLN1", "MSN", "IL6R", "LRP10", "PLP1", "ERMN", "QKI"]


def rank_mat(X: np.ndarray, cov: np.ndarray | None) -> np.ndarray:
    """Rows = genes; returns rank residuals per row (cov regressed out), centred."""
    R = np.apply_along_axis(stats.rankdata, 1, X)
    if cov is not None:
        D = np.column_stack([np.ones(X.shape[1]), cov])
        B = np.linalg.lstsq(D, R.T, rcond=None)[0]
        R = R - (D @ B).T
    return R - R.mean(axis=1, keepdims=True)


def corr_rows(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = y - y.mean()
    return (R @ y) / (np.sqrt((R ** 2).sum(axis=1)) * np.sqrt((y ** 2).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--gem", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n_spec", type=int, default=10000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1208)

    tg = pd.read_csv(a.targets, sep="\t")
    sets = {r.subtype: r.genes.split(",") for r in tg.itertuples()}
    sets["union"] = sorted({g for v in sets.values() for g in v})
    sets["neff_regulators"] = NEFF_REGULATORS
    gem = pd.read_csv(a.gem, sep="\t")["geneSymbols"].dropna().astype(str).str.strip('"')
    gem = set(gem)
    _, cls = neff_subtypes.load_centroids(a.data / "neff2021")
    excl = set(cls.index) | set(NEURON_MARKERS) | {g for v in CELL_MARKERS.values() for g in v}
    background = sorted(gem - set(sets["union"]) - excl)

    ref = pd.read_csv(a.ref, index_col=0)
    ref = ref[~ref.index.duplicated()]
    neu = ref[NEURONAL].max(axis=1)
    gli = ref[[c for c in ref.columns if c not in NEURONAL]].max(axis=1)
    ratio = np.log2((neu + 1) / (gli + 1))
    spec = pd.Series(np.where(ratio > 1, "neuron", np.where(ratio < -1, "glia", "nonspecific")), index=ref.index)

    per_gene, cohort_rows, null_rows = [], [], []
    for name, e, m in cohorts(a.data):
        if name not in INDEPENDENT:
            continue
        ad = (m.loc[e.columns.intersection(m.index), "group"] == "AD")
        e = e[ad.index[ad.values]]
        genes = cls.index.intersection(e.index)
        cent = cls.loc[genes].sub(cls.loc[genes].mean(axis=1), axis=0)
        Z = zscore_rows(e)
        ca = ca_score(Z.loc[genes], cent).values
        mk = [g for g in NEURON_MARKERS if g in e.index and g not in genes]
        neuron = Z.loc[mk].mean().values
        cand = sorted((set(background) | set(sets["union"]) | set(NEFF_REGULATORS)) & set(e.index))
        X = e.loc[cand].values.astype(float)
        R0 = rank_mat(X, None)
        r_ca = corr_rows(R0, stats.rankdata(ca))
        R1 = rank_mat(X, neuron[:, None])
        r_part = corr_rows(R1, resid_rank(ca, neuron[:, None]))
        r_neu = corr_rows(R0, stats.rankdata(neuron))
        S = np.clip(1 - r_part ** 2 / np.maximum(r_ca ** 2, 1e-12), 0, 1)
        g = pd.DataFrame({"gene": cand, "rho_ca": r_ca, "rho_ca_given_neuron": r_part, "rho_neuron": r_neu, "S": S},
                         ).set_index("gene")
        g["cohort"], g["n_ad"] = name, e.shape[1]
        expr_dec = pd.qcut(e.loc[cand].mean(axis=1).rank(method="first"), 10, labels=False)
        rho_dec = pd.qcut(g["rho_ca"].abs().rank(method="first"), 10, labels=False)
        g["stratum"] = expr_dec * 10 + rho_dec
        for sname, gs in sets.items():
            for x in gs:
                if x in g.index:
                    per_gene.append({"set": sname, "gene": x, **g.loc[x].drop("stratum").to_dict()})
        bg = g.loc[[x for x in background if x in g.index]]
        by = {k: v.index.values for k, v in bg.groupby("stratum")}
        for sname, gs in sets.items():
            if sname == "neff_regulators":
                continue
            sub = g.loc[[x for x in gs if x in g.index]]
            keep = sub[sub.rho_ca.abs() >= 0.1]
            obs = float(keep.S.median()) if len(keep) else float("nan")
            cohort_rows.append({"cohort": name, "n_ad": e.shape[1], "set": sname, "n_genes": len(sub),
                                "n_assoc": len(keep), "median_S": obs,
                                "median_abs_rho_ca": float(sub.rho_ca.abs().median()),
                                "share_pos_rho_neuron": float((sub.rho_neuron > 0).mean())})
            if sname != "union":
                continue
            strata = sub["stratum"].values
            for i in range(a.n):
                pick = [rng.choice(by[k]) if k in by and len(by[k]) else rng.choice(bg.index.values) for k in strata]
                ps = bg.loc[pick]
                pk = ps[ps.rho_ca.abs() >= 0.1]
                null_rows.append({"cohort": name, "n_ad": e.shape[1], "draw": i,
                                  "median_S": float(pk.S.median()) if len(pk) else float("nan")})
        print(name, e.shape[1], "done", flush=True)

    pg = pd.DataFrame(per_gene)
    pg.to_csv(a.out / "downstream_per_gene.csv", index=False)
    cr = pd.DataFrame(cohort_rows)
    cr.to_csv(a.out / "downstream_per_cohort.csv", index=False)
    nl = pd.DataFrame(null_rows)
    nl.to_csv(a.out / "downstream_null_union.csv", index=False)

    def pooled(df):
        d = df.dropna(subset=["median_S"])
        return float(np.average(d.median_S, weights=d.n_ad))

    report = {"plan": "manuscript/downstream_plan_2026-12-08.md", "sets": {}}
    for sname in [s for s in sets if s != "neff_regulators"]:
        d = cr[cr.set == sname]
        report["sets"][sname] = {"pooled_median_S": round(pooled(d), 3),
                                 "cohort_median_S": dict(zip(d.cohort, d.median_S.round(3))),
                                 "cohorts_ge_0.5": int((d.median_S >= 0.5).sum()),
                                 "n_genes_by_cohort": dict(zip(d.cohort, d.n_genes)),
                                 "n_assoc_by_cohort": dict(zip(d.cohort, d.n_assoc))}
    pn = nl.groupby("draw").apply(pooled, include_groups=False).values
    obs = report["sets"]["union"]["pooled_median_S"]
    p = 2 * min((pn >= obs).mean(), (pn <= obs).mean())
    report["union_vs_background"] = {"null_median": round(float(np.median(pn)), 3),
                                     "null_q05_q95": [round(float(np.quantile(pn, .05)), 3), round(float(np.quantile(pn, .95)), 3)],
                                     "p_two_sided": round(float(min(1.0, p + 1 / (len(pn) + 1))), 4)}
    u = report["sets"]["union"]
    verdict = ("inherit the axis" if u["pooled_median_S"] >= 0.5 and u["cohorts_ge_0.5"] >= 3
               else "not explained by the axis" if u["pooled_median_S"] < 0.25 else "partly explained")
    report["verdict_primary"] = verdict
    regs = pg[pg.set == "neff_regulators"]
    report["neff_regulators_median_S_by_cohort"] = regs.groupby("cohort").S.median().round(3).to_dict()

    # secondary: specificity class against expression-matched background (SEA-AD mean expression decile)
    mean_expr = ref.mean(axis=1)
    dec = pd.qcut(mean_expr.rank(method="first"), 10, labels=False)
    bgr = [x for x in background if x in ref.index]
    by_dec = {k: np.array([x for x in bgr if dec[x] == k]) for k in range(10)}
    spec_rows, ps = [], []
    for sname in ["A", "B", "C1", "C2", "union"]:
        gs = [x for x in sets[sname] if x in ref.index]
        obs = spec[gs].value_counts().reindex(["neuron", "glia", "nonspecific"], fill_value=0)
        frac_spec = (obs["neuron"] + obs["glia"]) / len(gs)
        dd = dec[gs].values
        null = np.empty(a.n_spec)
        for i in range(a.n_spec):
            pick = [rng.choice(by_dec[k]) for k in dd]
            s2 = spec[pick]
            null[i] = (s2 != "nonspecific").mean()
        p = 2 * min((null >= frac_spec).mean(), (null <= frac_spec).mean())
        p = min(1.0, p + 1 / (a.n_spec + 1))
        spec_rows.append({"set": sname, "n_in_ref": len(gs), **obs.to_dict(), "frac_specific": round(frac_spec, 3),
                          "null_median": round(float(np.median(null)), 3), "p_two_sided": round(p, 4)})
        if sname != "union":
            ps.append(p)
    from statsmodels.stats.multitest import multipletests
    q = multipletests(ps, method="fdr_bh")[1]
    for r, qq in zip(spec_rows[:4], q):
        r["q_bh"] = round(float(qq), 4)
    report["specificity"] = spec_rows
    (a.out / "downstream_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
