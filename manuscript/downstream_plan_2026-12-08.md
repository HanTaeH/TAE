# Downstream-consequence test: analysis plan (fixed before any result, 2026-12-08)

Reviewer 2 (round 12, M1-iii) asked for a concrete downstream consequence: do targets nominated from the
Neff et al. (2021) subtypes inherit the neuron–glia axis?

## Gene sets (read from the papers before any analysis)
- Lüleci et al. (2026) Table 2, candidate drug-target genes common to MSBB and ROSMAP:
  class A (21), class B (8), subtype C1 (66), subtype C2 (8). Primary set: the union (A ∪ B ∪ C1 ∪ C2).
- Neff et al. (2021) key regulators as already used in seaad_regulators_copath_v11.py (12 unique genes; "13" in the first version of this plan was a miscount, corrected after the run): descriptive only.
- Background: the 3,067 genes of Human-GEM v1.11.0 (the network Lüleci et al. drew targets from),
  minus the target genes, the classifier genes and the marker genes.

## Data
AD samples of the four independent cohorts (GSE33000, GSE132903, GSE118553 temporal, GSE125583), projected as
in the main analysis (C−A score, neuron score from the 16 neuron markers).

## Primary metric
For each gene g and cohort: ρ_g = Spearman(g, C−A score); ρ_g|n = partial Spearman adjusted for the neuron score.
Share of the subtype association carried by the neuron score: S_g = 1 − (ρ_g|n)² / ρ_g², clipped to [0, 1],
computed only for genes with |ρ_g| ≥ 0.1 in that cohort (others have no subtype association to explain).
Per cohort, the set statistic is the median S_g; the pooled statistic is the sample-size-weighted mean of the
cohort medians.

## Decision rule (fixed)
- "Targets inherit the axis": pooled median S ≥ 0.5 for the primary set and cohort median ≥ 0.5 in at least 3 of 4 cohorts.
- "Targets are not explained by the axis": pooled median S < 0.25.
- Otherwise: "partly explained".

## Comparison (reported, not part of the rule)
1,000 random Human-GEM background sets of the same size, each gene matched on the cohort's mean-expression decile
and on the decile of |ρ_g| with the C−A score (so that random genes have equally strong subtype association).
Empirical two-sided p for the pooled median S. This says whether targets are more or less axis-driven than any
equally subtype-associated metabolic gene.

## Secondary
- Per subtype list, the same metric (descriptive).
- SEA-AD specificity class (neuron-enriched, glia-enriched, non-specific; log2 ratio cut-off 1 as in the main
  analysis) of targets against expression-matched background, 10,000 draws, two-sided; BH-FDR over the 4 lists.
- Direction: sign of ρ(g, neuron score) for class A targets vs C1 targets (descriptive).

## Limits written in advance
Targets were nominated from MSBB/ROSMAP RNA-seq with the random-forest labels; we use public arrays and centroid
projection. A high S says the subtype association of a target in these cohorts is carried by neuronal signal; it
does not say the target is biologically irrelevant.
