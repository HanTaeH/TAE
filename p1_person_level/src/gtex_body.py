"""Is the person-level axis shared between the brain and other organs of the same person? (exploratory)

Added after gtex_axis.py showed that the SEA-AD response signature is a person-level axis in GTEx brain and is
not specifically tied to the death class (see CHANGELOG.md). A state of the whole body (temperature, hormones,
time of day, drugs) predicts that the brain score of a donor agrees with the score of the same signature in
other organs; an axis of the brain alone (or of the handling of the brain) predicts no agreement.
Method: brain donor score as in gtex_axis.py (13 brain tissues). In each non-brain tissue the same signature
  genes that pass the expression filter there are scored the same way. Spearman correlation between the brain
  donor score and the tissue score over shared donors. Reference: 500 random signatures matched by decile of
  mean brain expression, restricted in each tissue in the same way. Repeated with the death class added to
  the adjustment within tissue. The covariance between the brain score and the tissue score is split into
  the part from the same gene in both organs (as inherited expression differences would give) and the part
  from different genes (as one shared state would give). Pairs of samples that share no isolation or
  expression batch are also correlated on their own.
Inputs: arrays of gtex_prepare.py for brain (P1_GTEX) and body (P1_GTEX_BODY), gtex/gtex_signature.csv.
Outputs: gtex/gtex_body.json, gtex_body_scores.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
import common as cm
import gtex_axis as ga
from gtex_prepare import TISSUES, BODY

GB = os.environ.get("P1_GTEX_BODY", "p1/gtex_body")
NR = 500


def load(tissues, genes, gt, hardy):
    E, T = ga.load(tissues, genes, (), "nonmt", gt)
    if hardy:   # remove the death class within tissue (missing class kept as its own level)
        for ii in ga.by_tissue(T):
            H = pd.get_dummies(T.hardy.iloc[ii].fillna(9).astype(int), drop_first=True).values.astype(float)
            E[ii] = cm.zs(cm.resid(E[ii], H))
    return E, T


def donor_mean(sc, T):
    return pd.Series(ga.tissue_z(sc, T.tissue), index=T.donor.values).groupby(level=0).mean()


if __name__ == "__main__":
    out = f"{cm.OUT}/gtex"; rng = np.random.default_rng(cm.SEED + 22); res = {}
    sig = pd.read_csv(f"{out}/gtex_signature.csv"); Gb = pd.read_csv(f"{ga.GT}/genes.csv").set_index("symbol"); Go = pd.read_csv(f"{GB}/genes.csv").set_index("symbol")
    pc = [c for c in Gb.columns if c.startswith("pass_")]
    g = pd.read_csv(f"{cm.OUT}/programs/gene_correlation_with_response.csv.gz", index_col=0); g = g[(g.n_subclasses >= 15) & ~g.index.isin(list(cm.SEXG))]
    inG = g.index.intersection(Gb.index); pool = g.loc[inG][Gb.loc[inG, pc].all(axis=1).values]; genes = np.array(pool.index)
    gpos = pd.Series(np.arange(len(genes)), index=genes); pos = gpos.reindex(sig.gene[sig.side == "positive"]).values; neg = gpos.reindex(sig.gene[sig.side == "negative"]).values
    dec = pd.qcut(np.log2(Gb.reindex(genes).mean_tpm.values + 1), 10, labels=False); bydec = {k: np.where(dec == k)[0] for k in range(10)}
    picks = [ga.matched_random(rng, np.concatenate([pos, neg]), dec, bydec) for _ in range(NR)]
    scores = {}
    for hardy in (False, True):
        tag = "death_class_removed" if hardy else "main"; res[tag] = {}
        E, T = load(list(TISSUES), genes, ga.GT, hardy); brain = donor_mean(ga.score(E, pos, neg), T)
        rb = [donor_mean(ga.score(E, p[:len(pos)], p[len(pos):]), T) for p in picks]
        Mb = pd.DataFrame(E, index=T.donor.values).groupby(level=0).mean(); bb = T.groupby("donor").agg(bi=("batch_isolation", set), be=("batch_expression", set))
        tis = {}
        for t in BODY:
            ok = np.array([x in Go.index and bool(Go.at[x, "pass_" + t]) for x in genes]); loc = np.full(len(genes), -1); loc[ok] = np.arange(ok.sum())
            Et, Tt = load([t], genes[ok], GB, hardy)
            sub = lambda idx: loc[idx][loc[idx] >= 0]
            p_, n_ = sub(pos), sub(neg)
            if min(len(p_), len(n_)) < 30: continue
            s = pd.Series(ga.tissue_z(ga.score(Et, p_, n_), Tt.tissue), index=Tt.donor.values); tis[t] = s
            d = pd.concat([brain.rename("b"), s.rename("t")], axis=1).dropna(); rho = float(d.b.corr(d.t, method="spearman"))
            ref = []
            for p, b in zip(picks, rb):
                a_, c_ = sub(p[:len(pos)]), sub(p[len(pos):])
                x = pd.concat([b.rename("b"), pd.Series(ga.score(Et, a_, c_), index=Tt.donor.values).rename("t")], axis=1).dropna(); ref.append(x.b.corr(x.t, method="spearman"))
            ref = np.array(ref)
            res[tag][t] = {"donors_shared_with_brain": int(len(d)), "signature_genes_positive_negative": [int(len(p_)), int(len(n_))], "spearman_brain_vs_tissue": rho,
                           "random_abs_q50_q95_max": [float(x) for x in np.quantile(np.abs(ref), [.5, .95, 1])], "p_abs": cm.emp_p(rho, ref),
                           "random_signed_q05_q50_q95": [float(x) for x in np.quantile(ref, [.05, .5, .95])]}
            if not hardy:
                # same-gene and cross-gene parts of the covariance (donor means; genes present in both)
                w = np.zeros(len(genes)); w[pos] = 1; w[neg] = -1; w = w[ok]; com = Mb.index.intersection(pd.Index(Tt.donor.values))
                A = cm.zs(Mb.loc[com].values[:, ok]); Bm = cm.zs(pd.DataFrame(Et, index=Tt.donor.values).loc[com].values)
                tot = float((A @ w) @ (Bm @ w)); same = float(((A * Bm).sum(0) * w * w).sum()); sg = (A * Bm).sum(0) / (len(com) - 1)
                tb = Tt.set_index("donor").reindex(com); nsh = np.array([(tb.batch_isolation[x] not in bb.bi[x]) and (tb.batch_expression[x] not in bb.be[x]) for x in com])
                res[tag][t].update({"cross_gene_share_of_covariance": 1 - same / tot, "same_gene_correlation_signature_genes": float(sg[w != 0].mean()), "same_gene_correlation_all_genes": float(sg.mean()),
                                    "pearson_all_pairs": float(np.corrcoef(A @ w, Bm @ w)[0, 1]), "pairs_without_shared_batch": [int(nsh.sum()), float(np.corrcoef((A @ w)[nsh], (Bm @ w)[nsh])[0, 1])]})
            print(tag, t, json.dumps(res[tag][t]), flush=True)
        B = pd.DataFrame(tis); C = B.corr(method="spearman", min_periods=50); iu = np.triu_indices(len(C), 1)
        res[tag]["_between_non_brain_tissues"] = {"pair_spearman_median_min_max": [float(np.nanmedian(C.values[iu])), float(np.nanmin(C.values[iu])), float(np.nanmax(C.values[iu]))],
                                                  "matrix": C.round(3).to_dict()}
        v = [res[tag][t]["spearman_brain_vs_tissue"] for t in tis]; res[tag]["_summary"] = {"tissues": len(v), "median_spearman_brain_vs_tissue": float(np.median(v)), "range": [float(min(v)), float(max(v))],
                                                                                         "tissues_above_random_q95": int(sum(abs(res[tag][t]["spearman_brain_vs_tissue"]) > res[tag][t]["random_abs_q50_q95_max"][1] for t in tis))}
        if not hardy:
            scores = pd.concat([brain.rename("brain"), B], axis=1)
            res[tag]["_summary"]["cross_gene_share_of_covariance_range"] = [float(min(res[tag][t]["cross_gene_share_of_covariance"] for t in tis)), float(max(res[tag][t]["cross_gene_share_of_covariance"] for t in tis))]
            res[tag]["_summary"]["median_pearson_pairs_without_shared_batch"] = float(np.median([res[tag][t]["pairs_without_shared_batch"][1] for t in tis]))
            res[tag]["_summary"]["median_pearson_all_pairs"] = float(np.median([res[tag][t]["pearson_all_pairs"] for t in tis]))
    scores.to_csv(f"{out}/gtex_body_scores.csv")
    json.dump(res, open(f"{out}/gtex_body.json", "w"), indent=1)
    for tag in res: print(tag, json.dumps(res[tag]["_summary"]), json.dumps(res[tag]["_between_non_brain_tissues"]["pair_spearman_median_min_max"]))
