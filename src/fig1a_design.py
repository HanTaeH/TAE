"""Fig. 1a (v17): study design, redrawn to match the v16/v17 legend.

Three columns: data -> projection onto the published Neff et al. (2021) centroids -> analyses.
No data are read; the panel is a diagram. Colours and fonts follow main_figures.py.

Usage: python fig1a_design.py --out ../results/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED = "#1f1f1e", "#6b6a64"
FILL = {"data": "#f5f4f0", "scheme": "#e7f1fb", "bank": "#f8ecd9", "sn": "#e5f3ea", "core": "#ffffff", "ana": "#f5f4f0"}
plt.rcParams.update({"font.size": 7, "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.axis("off"); ax.set_xlim(0, 13.2); ax.set_ylim(1.2, 7.4)

    def box(x, y, w, h, head, body, kind):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=FILL[kind], ec=MUTED, lw=0.7 if kind != "core" else 1.1))
        ax.text(x + 0.1, y + h - 0.1, head, ha="left", va="top", fontsize=7, weight="bold", color=INK)
        ax.text(x + 0.1, y + h - 0.36, body, ha="left", va="top", fontsize=5.9, color=INK, linespacing=1.2)

    def arr(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8,
                                                             mutation_scale=7, shrinkA=0, shrinkB=0))

    # column headings
    for x, t in [(0.05, "Data"), (4.75, "Projection"), (7.45, "Analyses")]:
        ax.text(x, 7.25, t, fontsize=8, weight="bold", color=MUTED, va="center")

    # data column
    box(0.05, 5.75, 4.3, 1.25, "Subtype schemes",
        "Neff et al. 2021 classes A, B, C\n(CDR-normalised centroids, 271 genes)\nLi 2022, Lai 2022, Ma 2023 gene sets\nDe novo clusters per cohort", "scheme")
    box(0.05, 3.95, 4.3, 1.6, "Independent bulk cohorts (GEO)",
        "GSE33000 prefrontal (array)\nGSE132903 middle temporal (array)*\nGSE118553 temporal (+3 regions, array)\nGSE125583 fusiform (RNA-seq)*\nGSE106241 inferior temporal (Braak only)", "data")
    box(0.05, 2.95, 4.3, 0.8, "Same brain bank",
        "MSBB GSE84422: 17 regions, 106 subjects\nCDR, Braak, tangle and plaque density", "bank")
    box(0.05, 1.7, 4.3, 1.05, "Single-nucleus and reference",
        "SEA-AD MTG (84 donors), DLPFC (80)\nSEA-AD specificity classes for genes\nGTEx v8 cortex (residual axis)", "sn")

    # projection
    box(4.75, 3.45, 2.3, 1.9, "Each sample",
        "Correlation with the\nclass centroids A, B, C\n\nMain axis:\nC−A score", "core")

    # analyses column
    box(7.45, 5.65, 5.7, 1.35, "1  Random-gene benchmark",
        "C−A score vs neuron and glial marker scores\nNull genes matched on expression (1,000 sets)\nand on cell-type specificity and strength (500 sets),\nin both directions; classifier directions permuted", "ana")
    box(7.45, 4.4, 5.7, 1.05, "2  Spike-in power",
        "Composition-independent signal added to real data;\nrandom pseudo-classifiers give nominal size;\nsmallest signal found with 80% power", "ana")
    box(7.45, 3.15, 5.7, 1.05, "3  Normalisation and regions",
        "Severity (CDR) and cell-type (BRETIGEA) normalisation;\nagreement across 17 MSBB regions;\nde novo clusters and other schemes", "ana")
    box(7.45, 1.7, 5.7, 1.25, "4  Stage and single-nucleus",
        "Case–control, Braak and CDR, with neuron adjustment\nSEA-AD pseudobulks: pseudo-progression,\nneuropathology, NeuN histology; within-subclass tests\nSimulation: neuron loss vs per-cell change", "ana")

    # arrows: data -> projection
    for y in (6.37, 4.75, 3.35, 2.22):
        arr(4.35, y, 4.75, 4.4)
    # projection -> analyses
    for y in (6.32, 4.92, 3.67, 2.32):
        arr(7.05, 4.4, 7.45, y)

    ax.text(0.05, 1.42, "* GSE132903 and GSE125583 share 62 donors; pooled estimates were repeated without them.",
            fontsize=6, color=MUTED, va="center")

    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"Fig1a_design.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
