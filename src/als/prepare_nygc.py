"""Prepare NYGC ALS Consortium bulk RNA-seq for the subtype benchmark.

Inputs (/mnt/project-files/als-data/raw/): count_data_NYGC_ALS_Consortium.csv.gz (Zenodo 18989237, md5 34e47a2f...,
RSEM gene counts, GENCODE v30 Ensembl IDs), NYGC_Flagship_ST_1_3_Metadata.xlsx (Zenodo 20090702, md5 4f0ff6f2...).
Gene IDs -> symbols with the GENCODE v25 GTF shipped with DANCer (the annotation the classifier was built on);
IDs absent from v25 are dropped; several IDs with one symbol are summed.
Sample sheet: ST3 rows with used_in_analysis == TRUE, joined to donor-level ST1 (first row per donor).
Outputs (/mnt/project-files/als-data/processed/): counts_symbol.parquet (genes x samples), samples.tsv.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("/mnt/project-files/als-data/raw")
OUT = Path("/mnt/project-files/als-data/processed")
GTF = Path("/tmp/claude-0/ext/DANCer/GTF/gene/gencodeV25.primary_assembly_trimmed.gtf.gz")
CORTEX = {"Frontal_Cortex", "Lateral_Motor_Cortex", "Medial_Motor_Cortex", "Unspecified_Motor_Cortex"}
SPINAL = {"Cervical_Spinal_Cord", "Lumbar_Spinal_Cord", "Thoracic_Spinal_Cord", "Unspecified_Spinal_Cord"}


def gtf_map() -> pd.Series:
    m = {}
    with gzip.open(GTF, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "gene":
                continue
            gid = re.search(r'gene_id "([^"]+)"', p[8]).group(1).split(".")[0]
            m[gid] = re.search(r'gene_name "([^"]+)"', p[8]).group(1)
    return pd.Series(m)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x = pd.ExcelFile(RAW / "NYGC_Flagship_ST_1_3_Metadata.xlsx")
    st3 = pd.read_excel(x, "ST3", header=1, dtype=str)
    st1 = pd.read_excel(x, "ST1", header=1, dtype=str).drop_duplicates("donor_id")
    s = st3[st3["used_in_analysis"].eq("TRUE")].copy()
    s["tissue_group"] = np.where(s["tissue_clean"].isin(CORTEX), "Cortex",
                                 np.where(s["tissue_clean"].isin(SPINAL), "Spinal", "Other"))
    dcols = ["donor_id", "sex_call", "age_at_death", "age_at_symptom_onset", "site_of_motor_onset",
             "disease_duration_in_months", "c9orf72_max_call", "family_history_of_als_ftd"]
    s = s.merge(st1[dcols], on="donor_id", how="left")
    s = s.rename(columns={"rna_id": "sample_id", "disease_group": "group", "tissue_group": "tissue",
                          "disease_duration_in_months": "duration_months"})
    keep = ["sample_id", "donor_id", "tissue", "tissue_clean", "group", "rin", "pmi", "ph", "rna_prep", "rna_platform",
            "percent_assigned", "PCT_INTRONIC_BASES", "sex_call", "age_at_death", "age_at_symptom_onset",
            "site_of_motor_onset", "duration_months", "c9orf72_max_call", "family_history_of_als_ftd", "sra_run"]
    s[keep].to_csv(OUT / "samples.tsv", sep="\t", index=False)
    c = pd.read_csv(RAW / "count_data_NYGC_ALS_Consortium.csv.gz", index_col=0)
    c = c[c.columns.intersection(s["sample_id"])]
    gm = gtf_map()
    sym = c.index.str.split(".").str[0].map(gm)
    print("ensembl ids", len(c), "mapped to v25 symbols", int(sym.notna().sum()))
    c = c[sym.notna()].groupby(sym[sym.notna()]).sum()
    c = c.round().astype(np.int32)
    c.to_parquet(OUT / "counts_symbol.parquet")
    print("counts", c.shape)
    print(s.groupby(["tissue", "group"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
