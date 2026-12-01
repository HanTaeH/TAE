"""Spinal cord T6 with technical structure removed.

In the first T6 run the NMF clusters were associated with sequencing platform/prep (HiSeq manual vs NovaSeq
automated, chi2 p 2e-4) and sex (p 2e-4), so "less composition than random genes" may reflect batch and sex
genes among the 2,000 most variable genes. Here, before clustering and before the random-gene null:
  - chrX / chrY genes are removed (GENCODE v25 GTF);
  - every gene's VST is residualised on platform (rna_platform), sex, RIN and spinal level (cervical/lumbar/
    thoracic), keeping its mean.
Then the same T6: NMF k=2 on the 2,000 most variable genes, balanced accuracy of the five cell scores, share of
between-cluster variance explained, versus 200 random gene sets matched on expression decile x SEA-AD
specificity. Cell scores are recomputed on the adjusted data.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import als_benchmark as ab  # noqa: E402
import dancer  # noqa: E402

warnings.filterwarnings("ignore")
P = Path("/mnt/project-files/als-data/processed")
OUT = Path("/mnt/project-files/als-results/spinal_ALS_adjusted")
GTF = Path("/tmp/claude-0/ext/DANCer/GTF/gene/gencodeV25.primary_assembly_trimmed.gtf.gz")


def sex_genes() -> set:
    out = set()
    with gzip.open(GTF, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] == "gene" and p[0] in ("chrX", "chrY", "X", "Y"):
                out.add(re.search(r'gene_name "([^"]+)"', p[8]).group(1))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(P / "samples.tsv", sep="\t", index_col=0)
    s = s[(s["tissue"] == "Spinal") & (s["group"] == "ALS")]
    c = pd.read_parquet(P / "counts_symbol.parquet")[s.index]
    vst = dancer.vst_like(c)
    vst = vst[(c >= 10).mean(axis=1) >= 0.2]
    vst = vst.loc[vst.index.difference(list(sex_genes()))]
    rin = pd.to_numeric(s["rin"], errors="coerce")
    cov = pd.get_dummies(s[["rna_platform", "sex_call", "tissue_clean"]].astype(str), drop_first=True).astype(float)
    cov["rin"] = rin.fillna(rin.median())
    adj = ab.residualise(vst, cov.values)
    ref = pd.read_csv(ab.REF, index_col=0)
    ref = ref[~ref.index.duplicated()]
    rng = np.random.default_rng(ab.SEED + 7)
    res = ab.run_spinal(adj, OUT, 200, ref, rng)
    cl = pd.read_csv(OUT / "spinal_clusters_scores.csv", index_col=0).join(s)
    res["cluster_vs_platform"] = pd.crosstab(cl["rna_platform"], cl["nmf_cluster"]).to_dict("index")
    res["cluster_vs_sex"] = pd.crosstab(cl["sex_call"], cl["nmf_cluster"]).to_dict("index")
    res["n_genes_after_sex_removal"] = int(adj.shape[0])
    (OUT / "report.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
