# Comparison of the person-level axis with experiments that changed the temperature (exploratory)

Written 2026-12-04 (Korean time), before any expression value of the experiments listed here was read.
Read so far: the SRA metadata of the studies in recount3 (titles, abstracts, sample attributes;
`recount_catalog.py`), the gene annotation files of recount3, and one gene-count file of a study that is
not a candidate (SRP009790), to learn the file format. The results in SEA-AD and GTEx that define the axis
already exist (CHANGELOG.md). This comparison is not part of the pre-specified analysis plan.

## Question

The person-level axis (CIRBP and RBM3 at one end, heat-shock genes at the other) carries most of the
consensus response in SEA-AD and exists in GTEx. That its larger part is the temperature of the body
before death is an inference from a few marker genes. Experiments that changed only the temperature of
cells give the temperature program without that inference. Two questions:

1. Do the genes that respond to temperature in experiments, apart from the markers already used to name
   the axis, lie at the matching ends of the axis?
2. Is that specific to temperature, or do other stresses (hypoxia, stress of the endoplasmic reticulum,
   glucocorticoids, inflammation) line up with the axis as well?

## Data

recount3 (uniformly processed SRA studies, human GENCODE v26 and mouse GENCODE M23 gene sums). It is the
only public expression collection reachable from the analysis environment, so the experiments were taken
from its own study list: 8,802 human and 10,116 mouse studies, screened with fixed patterns
(`recount_catalog.py`, output `recount_screen.csv`), then read by title, abstract and sample attributes.
The runs of each contrast are fixed in `temperature_contrasts.csv`, written by `temperature_design.py`
from the metadata alone.

Direction of every contrast: "high" minus "low" = warmer minus cooler, or treated minus control.

| Id | Class | Study | Contrast (high against low) | Units |
|---|---|---|---|---|
| T1 | mild range | ERP020468 (human) | regulatory T cells at 37 against 33 degrees, paired by donor | 3, 3 |
| T2 | mild range | SRP081516 (mouse) | NIH3T3 fibroblasts at 38 against 33 degrees, at least 6 h at the temperature | 6, 6 |
| T3 | mild range | SRP015331 (mouse) | embryonic fibroblasts at 37 against 32 degrees | 2, 2 |
| T4 | mild range | SRP034737 (human) | neural aggregates from stem cells, 39 degrees for 24 h against 37 | 2, 2 |
| T5 | mild range, in vivo | SRP189061 (mouse) | hypothalamus of lactating mice kept at 36 against 25 degrees ambient | 8, 8 |
| H1 | heat shock | SRP072687 (human) | HEK293, heat shock against control | 3, 3 |
| H2 | heat shock | ERP005426 (human) | U2OS, 43 degrees for 4 h against untreated | 3, 3 |
| H3 | heat shock | SRP053191 (mouse) | NIH3T3, heat stress for 135 min against control | 3, 3 |
| H4 | heat shock | SRP100979 (mouse) | quadriceps of wild-type mice after whole-body heat shock against sham | 2, 2 |
| X1 | deep cold | SRP097613 (human) | neurons from stem cells at 37 against 4 degrees (1 h and 4 h, block) | 4, 4 |
| X2 | sleep deprivation | SRP143453 (mouse) | prefrontal cortex after 5 h without sleep against home cage, same time of day | 5, 5 |
| C1 | hypoxia | SRP136263 (human) | cortical spheroids, 48 h hypoxia against control, paired, lanes summed | 4, 4 |
| C2 | hypoxia | SRP068971 (human) | HEB astroglial cells, hypoxia against normoxia | 3, 3 |
| C3 | ER stress | SRP053191 (mouse) | NIH3T3, tunicamycin for 405 min against control (controls of H3) | 3, 3 |
| C4 | ER stress | SRP115217 (human) | normal human astrocytes, tunicamycin against vehicle | 3, 3 |
| C5 | glucocorticoid | SRP033351 (human) | airway smooth muscle cells of four donors, dexamethasone against untreated, paired | 4, 4 |
| C6 | glucocorticoid | SRP188147 (mouse) | arcuate nucleus, corticosterone for 2 days against vehicle | 5, 5 |
| C7 | inflammation | SRP112887 (human) | HEK293, TNF for 3 h against vehicle | 3, 3 |
| C8 | inflammation | SRP066489 (mouse) | brain cells sorted after lipopolysaccharide against vehicle (block = cell type) | 14, 14 |

Variants that are reported but not counted in the rules: T5b and T5c (pituitary and mammary gland of the
mice of T5), H3b (heat stress 45 min), C3b (tunicamycin 135 min, the time point of H3), C6b
(corticosterone for 4 weeks).

Classes. "Mild range" = both temperatures between 32 and 39 degrees, which a living body can have. "Heat
shock" = 42 degrees or more, or labelled heat shock without a temperature. X1 (4 degrees) is outside the
range of a living body. X2 is a state in which the cortex of a mouse is warmer (waking), but it is not a
manipulation of temperature alone. T5 changes the surroundings of the animal, not the brain directly.
C8 is not free of temperature either (lipopolysaccharide changes the body temperature of mice).

Considered and not used: SRP064222 (one control), SRP041753 (no untreated control), SRP035393 (one sample
per condition), SRP155870 (CAGE of muscle in torpor), SRP182641 (stem cells; optional and left out),
ERP005876 and ERP014045 (the conditions of the samples are not in the metadata), SRP038987 (no replicates),
SRP242090, SRP110507, SRP012584, SRP144332, SRP121471, SRP118944, SRP131140 (design does not isolate the
temperature).

## Signature of a contrast

- Values: recount3 gene sums; runs of one unit summed; divided by the sum over non-mitochondrial genes and
  multiplied by 10^6; log2(x + 1).
- Genes: human studies by the gene name of GENCODE v26. Mouse genes are mapped through the MGI id of the
  mouse annotation to the HGNC table (`hgnc_complete_set`, column `mgd_id`); only one-to-one pairs are kept.
  Where a human gene name has several rows, the row with the largest total is kept.
- Filter: mean of the log values over the units of the contrast at least 1.
- Statistic: d = b / (s + s0), where b is the difference high minus low from a least-squares fit with the
  block indicators, s the residual standard deviation and s0 the median of s over the filtered genes (the
  floor keeps genes with a chance-small s out of the top when there are two units per group).
- Candidate genes: the 5,105 genes of the GTEx analysis (measured in at least 15 SEA-AD subclasses, passing
  the filter in all 13 GTEx brain tissues, sex-linked genes removed) that pass the filter of the contrast.
- Signature: the 100 candidates with the largest d (up) and the 100 with the smallest d (down).
- Strict version (primary): removed before ranking are the 200 genes of the axis signature (they define
  the axis score in GTEx), CIRBP, RBM3, the 20 heat-shock genes of `programs.py` and the eleven fever genes
  of `fever_genes.py`. Full version (secondary): nothing removed.

Check of each experiment (all filtered genes of the experiment, before any removal): rank percentile of d
for the markers of its class. Temperature contrasts are valid if CIRBP or RBM3 is at or below 0.05, or the
median of HSPA1A, HSPA1B, DNAJB1, HSPH1 is at or above 0.95. Comparison contrasts are valid if the median
of their markers is at or above 0.95: hypoxia VEGFA, BNIP3, EGLN3, ADM, CA9; ER stress HSPA5, DDIT3,
HERPUD1, SEL1L, XBP1; glucocorticoid FKBP5, TSC22D3, PER1, KLF9; inflammation NFKBIA, TNFAIP3, ICAM1,
NFKB2 (markers that are not measured are skipped). A contrast that fails is shown but not counted.

## Readouts

A. Gene level. Loading of a gene on the axis in SEA-AD = its mean correlation with the response over the
   subclasses (`gene_correlation_with_response.csv.gz`); in GTEx = correlation across the 382 donors
   between the gene (donor mean over the 13 brain tissues of the standardized residuals) and the axis
   score of the donor. Positive loading = the end of the heat-shock genes; CIRBP is at the negative end.
   Statistic: delta = mean loading of the up genes minus mean loading of the down genes, for each loading.
   Reference: 10,000 random signed sets of the same size from the candidates of the contrast (after the
   same removals), each gene matched by decile of mean expression in GTEx. Expected sign for every
   temperature contrast: positive. p one-sided for the temperature contrasts, two-sided for the others.
   Also given: Spearman correlation between d and the loading over all candidates (no threshold).
B. Donor level, GTEx (13 brain tissues, 382 donors). Score of a sample = mean standardized residual of the
   up genes minus that of the down genes; standardized within tissue; donor mean. Spearman correlation
   with the axis score, and with the mean of CIRBP and RBM3 (expected negative for temperature contrasts);
   ratio of the standard deviation in slow to fast deaths. Reference: 1,000 random signed sets as in A.
C. Donor level, SEA-AD (as in `gtex_reverse.py`): score per subclass from the deviations, donor mean over
   the core regions and subclasses; Spearman correlation with the response R; partial correlation with
   dementia (covariate set A); the association of R with dementia after adding the score. Reference: 300
   random signed sets from the candidate pool.
D. Agreement between experiments: Spearman correlation of d between every pair of contrasts over the
   shared candidates (strict removals applied).

Variants (reported, not counted): 50 and 200 genes per side; random sets matched also by decile of gene
length (span in GENCODE v26); the full version.

## Reading rules (fixed before the analysis)

1. Only valid contrasts count (check above).
2. "The axis carries the experimental temperature program beyond the known markers": among the valid
   contrasts of T1 to T4, a majority and at least two have delta above 0 with p below 0.05 in both loadings
   in the strict version, and none has a significant negative delta (two-sided p below 0.05). If this
   holds only in the full version: "only through the known markers and the genes that define the axis".
   If valid contrasts are significant in opposite directions: "no consistent direction".
3. "More than other stresses": the median delta of the valid T1 to T4 exceeds the median absolute delta of
   every comparison class (hypoxia, ER stress, glucocorticoid, inflammation) in both loadings. Otherwise
   the classes with an equal or larger median are named, and the reading is "the axis lines up with these
   stresses at least as much; not specific to temperature".
4. The heat-shock class (H1 to H4) is read by rules 2 and 3 on its own: whether the axis is the response
   to heat shock beyond the heat-shock genes themselves.
5. T5, X1 and X2 are described and not counted.
6. The donor-level readouts B and C are reported next to A with the same count (beyond the 95th percentile
   of the random sets in the expected direction). The association with dementia in C is interpreted only
   if rule 2 is met.
7. No share is derived: a signature cannot tell how much of the axis is temperature.

## Limits known in advance

Most experiments are in cells that are not brain cells, and several are in mouse; the mapping keeps only
one-to-one gene pairs. Several contrasts have two units per group. Heat in a living animal also changes
drinking, feeding and hormones. The experiments are those that recount3 holds (SRA studies up to about
2019) and that one screen found. Random gene sets do not carry the correlation between genes, so the
comparison stresses are the more demanding reference.
