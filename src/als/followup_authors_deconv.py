"""Cross-check with the consortium's own deconvolution (ST7, MuSiC; cortex reference Mathys 2023, spinal reference
PMID 36731429) and clinical follow-ups.

Reads the outputs of als_benchmark.py (cortex_ALS/cortex_calls_scores.csv, spinal_ALS/spinal_clusters_scores.csv)
and /mnt/project-files/als-data/processed/{samples.tsv, ST7_deconvolution_long.tsv}.
Cortex (sample level, ALS):
  - mean MuSiC fractions by DANCer subtype; Kruskal p per cell type
  - R^2 of both logits on MuSiC CLR fractions; Spearman with the MuSiC neuron (Exc + Inh) fraction
  - calls by region (frontal vs motor) and within-donor agreement across cortex samples
Survival (donor level; first cortex sample per donor; all ALS donors deceased so every duration is an event):
  Cox PH of ALS-Glia vs rest: unadjusted; + MuSiC neuron fraction; + all MuSiC CLR; + our 5 marker scores;
  and the MuSiC neuron fraction alone. Also age at onset and site of onset as covariates in a sensitivity model.
Spinal (sample level, ALS): MuSiC fractions by NMF cluster; R^2 of cluster label on MuSiC CLR (logistic, balanced
accuracy by 5-fold CV).
Cortex-cord concordance: donors with both a cortex DANCer call and a cord NMF cluster.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
R = Path("/mnt/project-files/als-results")
P = Path("/mnt/project-files/als-data/processed")
MARK = ["neuron", "astrocyte", "microglia", "oligodendrocyte", "endothelial"]


def clr(df):
    L = np.log(df.values + 0.01)
    return (L - L.mean(1, keepdims=True))[:, :-1]


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def cox(t, X, names):
    from statsmodels.duration.hazard_regression import PHReg
    m = PHReg(t, X, status=np.ones(len(t))).fit()
    ci = m.conf_int()
    return {n: {"HR": round(float(np.exp(m.params[i])), 3), "CI95": [round(float(np.exp(ci[i, 0])), 3),
                                                                     round(float(np.exp(ci[i, 1])), 3)],
                "p": float(m.pvalues[i])} for i, n in enumerate(names)}


def main() -> None:
    out = {}
    s = pd.read_csv(P / "samples.tsv", sep="\t").set_index("sample_id")
    st7 = pd.read_csv(P / "ST7_deconvolution_long.tsv", sep="\t")
    wide = {t: g.pivot_table(index="Sample", columns="cell type", values="estimate") for t, g in st7.groupby("tissue")}

    # ---------------- cortex
    c = pd.read_csv(R / "cortex_ALS/cortex_calls_scores.csv", index_col=0).join(s)
    mu = wide["Cortex"].reindex(c.index)
    ok = mu.notna().all(axis=1)
    mu = mu[ok]
    cc = c[ok]
    mu = mu.div(mu.sum(axis=1), axis=0)
    neu = mu["Excitatory"] + mu["Inhibitory"]
    co = {"n_with_music": int(ok.sum()), "n_total": int(len(c)),
          "music_mean_by_subtype": mu.groupby(cc["subtype"]).mean().round(3).to_dict("index"),
          "kruskal_p": {k: float(stats.kruskal(*[g.values for _, g in mu[k].groupby(cc["subtype"])]).pvalue)
                        for k in mu.columns}}
    for lg in ("logit_glia_vs_ox", "logit_te_vs_ox"):
        co[lg] = {"r2_music_clr": round(r2(cc[lg].values, clr(mu)), 3),
                  "r2_markers": round(r2(cc[lg].values, cc[MARK].values), 3),
                  "r2_music_plus_markers": round(r2(cc[lg].values, np.column_stack([clr(mu), cc[MARK].values])), 3),
                  "rho_music_neuron": round(float(stats.spearmanr(cc[lg], neu)[0]), 3)}
    co["rho_music_neuron_vs_marker_neuron"] = round(float(stats.spearmanr(neu, cc["neuron"])[0]), 3)
    co["calls_by_region"] = pd.crosstab(c["tissue_clean"], c["subtype"]).to_dict("index")
    d = c.groupby("donor_id")["subtype"].agg(lambda x: x.nunique())
    multi = c.groupby("donor_id").size() > 1
    co["donors_multi_sample"] = int(multi.sum())
    co["donors_multi_sample_all_same_call"] = round(float((d[multi] == 1).mean()), 3)
    out["cortex"] = co

    # ---------------- survival, donor level
    cs = cc.assign(music_neuron=neu).join(pd.DataFrame(clr(mu), index=mu.index,
                                                        columns=[f"clr_{k}" for k in mu.columns[:-1]]))
    cs = cs.sort_values(["donor_id", "tissue_clean"]).drop_duplicates("donor_id")
    cs["duration_months"] = pd.to_numeric(cs["duration_months"], errors="coerce")
    cs = cs[cs["duration_months"].notna() & (cs["duration_months"] > 0)]
    t = pd.to_numeric(cs["duration_months"]).values
    glia = (cs["subtype"] == "ALS-Glia").astype(float).values
    z = lambda a: (a - np.nanmean(a, 0)) / np.nanstd(a, 0)
    sv = {"n_donors": int(len(cs)), "median_months_by_subtype": cs.groupby("subtype")["duration_months"].median().to_dict(),
          "n_by_subtype": cs["subtype"].value_counts().to_dict()}
    sv["glia_unadjusted"] = cox(t, glia[:, None], ["glia"])
    sv["glia_plus_music_neuron"] = cox(t, np.column_stack([glia, z(cs["music_neuron"].values)]), ["glia", "music_neuron"])
    clrc = [k for k in cs.columns if k.startswith("clr_")]
    sv["glia_plus_music_clr"] = cox(t, np.column_stack([glia, z(cs[clrc].values)]), ["glia"] + clrc)
    sv["glia_plus_markers"] = cox(t, np.column_stack([glia, z(cs[MARK].values)]), ["glia"] + MARK)
    sv["music_neuron_only"] = cox(t, z(cs["music_neuron"].values)[:, None], ["music_neuron"])
    sv["marker_neuron_only"] = cox(t, z(cs["neuron"].values)[:, None], ["neuron"])
    sv["glia_logit_continuous"] = cox(t, z(cs["logit_glia_vs_ox"].values)[:, None], ["logit_glia_vs_ox"])
    sv["glia_logit_plus_music_neuron"] = cox(t, z(cs[["logit_glia_vs_ox", "music_neuron"]].values),
                                             ["logit_glia_vs_ox", "music_neuron"])
    age = pd.to_numeric(cs["age_at_symptom_onset"], errors="coerce")
    bulbar = cs["site_of_motor_onset"].astype(str).str.contains("Bulbar", case=False).astype(float).values
    okc = age.notna().values
    if okc.sum() > 50:
        Xc = np.column_stack([glia, z(age.values.astype(float)), bulbar])[okc]
        sv["glia_plus_onset_age_site"] = cox(t[okc], Xc, ["glia", "onset_age", "bulbar"])
        sv["glia_plus_onset_age_site_music_neuron"] = cox(
            t[okc], np.column_stack([Xc, z(cs["music_neuron"].values)[okc]]), ["glia", "onset_age", "bulbar", "music_neuron"])
    out["survival_cortex_donor"] = sv

    # ---------------- spinal
    sp_path = R / "spinal_ALS_adjusted/spinal_clusters_scores.csv"
    if sp_path.exists():
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
        sp = pd.read_csv(sp_path, index_col=0).join(s)
        ms = wide["Spinal Cord"].reindex(sp.index)
        okk = ms.notna().all(axis=1)
        ms, spp = ms[okk], sp[okk]
        ms = ms.div(ms.sum(axis=1), axis=0)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1)
        acc = cross_val_score(LogisticRegression(max_iter=3000), stats.zscore(clr(ms), axis=0), spp["nmf_cluster"],
                              cv=cv, scoring="balanced_accuracy").mean()
        out["spinal"] = {"n_with_music": int(okk.sum()),
                         "music_mean_by_cluster": ms.groupby(spp["nmf_cluster"]).mean().round(3).to_dict("index"),
                         "balanced_acc_cluster_from_music": round(float(acc), 3),
                         "cluster_by_level": pd.crosstab(spp["tissue_clean"], spp["nmf_cluster"]).to_dict("index")}
        # cortex-cord concordance by donor (majority calls)
        cmaj = c.groupby("donor_id")["subtype"].agg(lambda x: x.value_counts().index[0])
        smaj = sp.groupby("donor_id")["nmf_cluster"].agg(lambda x: x.value_counts().index[0])
        both = cmaj.to_frame("cortex").join(smaj.rename("cord"), how="inner")
        out["cortex_cord"] = {"n_donors": int(len(both)), "crosstab": pd.crosstab(both["cortex"], both["cord"]).to_dict("index"),
                              "fisher_glia_vs_glia_cluster_p": float(stats.fisher_exact(pd.crosstab(
                                  both["cortex"] == "ALS-Glia", both["cord"] == 1).values)[1])}
        # survival on the cord clusters
        sd = sp.sort_values(["donor_id", "tissue_clean"]).drop_duplicates("donor_id")
        sd["duration_months"] = pd.to_numeric(sd["duration_months"], errors="coerce")
        sd = sd[sd["duration_months"].notna() & (sd["duration_months"] > 0)]
        sdm = ms.reindex(sd.index)
        okd = sdm.notna().all(axis=1).values
        sd, sdm = sd[okd], sdm[okd].div(sdm[okd].sum(axis=1), axis=0)
        tt = pd.to_numeric(sd["duration_months"]).values
        g = sd["nmf_cluster"].values.astype(float)
        out["survival_cord_donor"] = {
            "n_donors": int(len(sd)), "median_months_by_cluster": sd.groupby("nmf_cluster")["duration_months"].median().to_dict(),
            "glia_cluster_unadjusted": cox(tt, g[:, None], ["glia_cluster"]),
            "glia_cluster_plus_music_neurons": cox(tt, np.column_stack([g, z(sdm["Neurons"].values)]), ["glia_cluster", "music_neurons"]),
            "glia_cluster_plus_music_clr": cox(tt, np.column_stack([g, z(clr(sdm))]), ["glia_cluster"] + [f"clr_{k}" for k in sdm.columns[:-1]])}
    (R / "followup_authors_deconv.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
