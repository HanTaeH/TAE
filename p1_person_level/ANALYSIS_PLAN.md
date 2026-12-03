# P1 analysis plan: person-level cellular response across ten brain regions (SEA-AD)

Version 1.0, fixed on 2026-12-03 before the full analysis was run. Later changes go to `CHANGELOG.md`
with the date and the reason; this file is not edited after the first results exist.

## 0. What had been seen when this plan was written

A pilot on the same data (2026-12-03; `next-study-2026-12/person-level-pilot/`) used 18 subclasses, a
simplified score and ordinal pathology stages. It showed gene-level person shares (ICC medians 0.39 to
0.66), cross-region agreement of the pathology-adjusted response (0.70 to 0.93, but 0.40 to 0.72 for random
directions), and a dementia association of the consensus response (partial correlation 0.34 given the
global progression score, 0.26, 0.22 and 0.18 as ordinal pathology and co-pathology stages were added).

Sections 5.1 to 5.3 therefore repeat pilot analyses with the final pipeline ("pilot-informed"). Sections
5.4 to 5.8 use information that the pilot never touched (quantitative neuropathology, supertype
composition, within-person contrasts, replicate chemistry, non-core regions against dementia, gene
programs) and are specified blind. No analysis here is confirmatory in the strict sense, because all of it
uses one cohort; SEA-AD is the independent cohort relative to the original report (Mount Sinai, ROSMAP).

## 1. Questions

1. How large is the person-level share of within-cell-type expression across regions, and what explains it?
2. Does a pathology-adjusted response score reproduce the three claims of Dong et al. (2026 preprint,
   doi 10.21203/rs.3.rs-11296978/v1) in an independent open cohort: cross-region agreement, donor identity
   as the main source of variance, and association with cognition?
3. Are those properties specific to the disease-associated direction, or shared by arbitrary directions?
4. Does the association with dementia survive quantitative local pathology, co-pathology and a correction
   for measurement error in pathology?
5. Is the disease-associated response local (it follows local pathology within a person) or person-wide?
6. What is it made of: gene programs, cell classes, supertype composition, technical or agonal proxies,
   tissue-level gliosis and neuron density?

## 2. Data

All inputs are open and downloaded without credentials.

- Pseudobulk objects, 29 subclasses, SEA-AD multiregion release 2026-06-22
  (`sea-ad-single-cell-profiling/Multiregion_2026/pseudobulk_objects/`). Rows are region x supertype x
  library; X holds UMI counts; obs holds donor metadata.
- `Global_and_Local_CPS.20260105.csv` (continuous pseudo-progression score, global and local, with
  amyloid and tau parts; nine regions, none for LEC).
- Quantitative neuropathology, `sea-ad-quantitative-neuropathology/full-tabular-data/*_20250922.csv`:
  AT8, 6E10, pTDP-43, alpha-synuclein, NeuN, GFAP, Iba1 for MTG, DFC, MEC, HIP, STG, V1C (84 donors) and
  ITG (43); AT8 and 6E10 for AnG and FI (43). "Grey matter" rows are used.

Unit of analysis: donor x region x subclass, summing counts over supertypes and libraries of the main
chemistry of each region (MTG, DFC, MEC: 10Xv3.1; ITG, STG, V1C: 10xV3.1_HT; AnG, FI, HIP, LEC:
10xMulti). Libraries of a second chemistry (MTG 28 donors, DFC 21, V1C 20) form a replicate set and are
never mixed with the main set. Libraries of one donor from different regions almost never share a batch
(at most 1% of donors for any pair of regions).

Region sets: CORE = MTG, MEC, DFC (84 donors); WIDE = all ten regions (43 donors with at least six).

Inclusion: a sample needs at least 50 nuclei. A subclass enters the primary set when at least 60 donors
have two or more CORE samples (20 subclasses expected). Genes: mean CPM of at least 20 in the subclass;
mitochondrial genes and a fixed list of sex-linked genes are removed. Expression is log2(CPM + 1).

## 3. Covariates

- Technical, sample level (T): log10 nuclei, log10 UMIs per nucleus, genes detected.
- Donor: age at death, sex, APOE e4 count, PMI, brain pH, RIN.
- Pathology sets, nested:
  - A (as in Dong et al.): CPS_Global, age, sex, PMI.
  - B (staging): A + CPS_Global_ABeta, CPS_Global_pTau, Braak (0 to 6), Thal (0 to 5), CERAD (0 to 3),
    LATE-NC stage (0 to 3), Lewy body disease (0 none or olfactory, 1 brainstem or amygdala, 2 limbic,
    3 neocortical), CAA (0 to 3), arteriolosclerosis (0 to 2).
  - C (quantitative): B + the mean over CORE regions of within-region z-scores of log10 AT8 % area,
    6E10 % area, pTDP-43 % area, alpha-synuclein % area and NeuN-positive cell density.
- Outcome: dementia (clinical consensus, binary). Secondary: last MMSE and last CASI with the interval to
  death as a covariate; harmonized cognitive domain scores if they become available.

## 4. Scores

4.1 Person share. Within a subclass and region, log expression is residualized on a covariate model and
standardized. ICC(1) over regions is computed per gene with the unbalanced one-way estimator. Models:
M0 region only; M1 + local CPS amyloid and tau; M2 + age, sex, APOE e4; M3 + PMI, pH, RIN; M4 + T;
M5 + the first two principal components of centred-log-ratio supertype proportions (within region).
Null: donor labels permuted within region (20 permutations). Ceiling: ICC between the two chemistries of
the same region.

4.2 Disease direction. Five donor folds (seed 20261203, the same folds for every subclass). In the
training donors, gene weights are the mean product of region-standardized expression and region-
standardized CPS_Local over all regions; the 500 genes with the largest absolute weight are kept. A
held-out sample's score is the weighted mean of its standardized expression over those genes.

4.3 Deviation. Within region, the score is regressed on CPS_Global, age, sex, PMI and genes detected; the
standardized residual is the sample deviation D. The consensus response R of a donor is the mean of D
over CORE regions and primary subclasses (at least half of the cells present). Class-level responses
(excitatory, inhibitory, astrocyte, microglia-PVM, oligodendrocyte, OPC) are defined the same way.

4.4 Nulls for direction specificity.
- Null 1a: for each fold, 500 random genes matched to the selected genes by decile of mean expression,
  carrying the real weights in random order (1,000 draws).
- Null 1b: as 1a, matched also by quintile of the M0 person share (1,000 draws).
- Null 2: the donors' CPS_Local profiles are permuted among donors and the whole procedure of 4.2 and 4.3
  is repeated; deviations use the real covariates (500 permutations).

## 5. Analyses

5.1 Person-share map (pilot-informed, descriptive). Per subclass: median and quartiles of gene ICC under
M0 to M5 in CORE and WIDE, the share of genes above the 95th percentile of the null, the ceiling, and the
share of between-donor variance of donor means explained by donor covariates. Genes with well-known
common regulatory or copy-number variants (for example GSTM1, ERAP2, HLA-DRB5) serve as positive controls.
Person-level axes: principal components of donor-mean residual profiles in MTG and MEC, tested in DFC.

5.2 Dementia association (pilot-informed; primary). Statistic: partial Spearman correlation between R and
dementia given a covariate set, computed on rank residuals. Three tests in fixed order, T1 given A, T2
given B, T3 given C, each two-sided at 0.05; testing stops at the first non-significant result, and every
estimate is reported with a donor bootstrap interval (2,000 resamples) whatever the outcome. The governing
p-value of each test is the largest of the Freedman-Lane permutation p (10,000 permutations), the Null 1b
p and the Null 2 p. With 84 donors the power for a partial correlation of 0.30 is about 78% under A and
about 69% under C, so a non-significant T2 or T3 is reported as inconclusive, not as absence.

5.3 Agreement across regions and source of variance (pilot-informed). Mean pairwise correlation of
deviations over region pairs (CORE and WIDE), same subclass and consensus, against Null 1a and 1b.
Variance components of D (donor, donor x region, donor x subclass, residual) against the same nulls.

5.4 Local or person-wide (blind). Scores are residualized on T only and standardized within region and
subclass; the consensus per donor and region is the mean over subclasses. Local pathology L is the
within-region z-score of log10 AT8 % area (primary), of 6E10 % area and CPS_Local (secondary). With the
donor mean Lbar, the between-person slope (donor means on Lbar) and the within-person slope (donor-centred
score on L - Lbar) are estimated for donors with at least three regions. The within-person slope is
tested by permuting whole within-person profiles among donors (5,000 permutations). Slopes are also given
after correction for unreliability of L, using left-right replicates in hippocampus and entorhinal
cortex and a grid of 0.9, 0.8 and 0.7. Shares of score variance: person mean pathology, within-person
pathology, person-level remainder, residual.

5.5 Measurement error in pathology (blind). For T1 to T3 on the linear scale, the partial correlation is
recomputed after replacing the variance of every pathology covariate by reliability x variance
(classical error), for reliabilities 1.0 to 0.5 in steps of 0.1. The tipping point is the reliability at
which the estimate reaches zero or its interval covers zero; it is compared with empirical reliabilities
(left-right, MTG against STG, area against cell count). A simulation with no person-level response checks
the correction under a binary outcome.

5.6 Histology (blind). In MTG and in DFC: astrocyte deviation against log GFAP % area, microglia-PVM
deviation against log Iba1 % area, mean neuronal deviation against log NeuN density, each as a partial
Spearman correlation given local AT8, 6E10, age, sex and PMI. Six tests, Holm correction.

5.7 Gene programs (blind, descriptive). Fifty Hallmark sets, a heat-shock set and an immediate-early
set: person share of the set score and its partial association with dementia given A and C (consensus over
subclasses), Benjamini-Hochberg over the 52 sets. Gene-level correlation with R computed with the gene's
own subclass left out, followed by a rank enrichment test.

5.8 Robustness. Supertype composition added to the sample-level adjustment (M5 covariates), and direct
standardization to reference supertype proportions where every supertype has data; pH and RIN added; the
replicate chemistry; the seven non-core regions alone (43 donors); the 11 severely affected donors
excluded; ADNC High donors only (31 with dementia, 11 without); 200 or 1,000 genes; 20 or 100 nuclei; the
direction learned on AT8; each region and each subclass left out in turn; C without NeuN density.

## 6. Reading rules, stated in advance

- The original report is reproduced when T1 is significant with a positive sign (a more disease-like
  response than expected for pathology goes with dementia).
- The association is robust to pathology when T3 is significant; attenuated when T1 is significant but the
  T3 estimate is below half of T1 or its interval covers zero.
- Measurement error is a sufficient explanation when the tipping-point reliability is at or above the
  lower end of the empirical reliabilities.
- The response is called person-wide when the person-level parts of the score variance (person mean
  pathology plus person-level remainder) exceed the within-person pathology part after the reliability
  correction, and local otherwise; both slopes are reported in either case.
- Specificity is claimed only for statistics outside the central 95% of Null 1b and Null 2.

## 7. Outputs

Tables under `p1_person_level/results/` (one CSV or JSON per analysis, with the seed and the number of
donors), code under `p1_person_level/src/`, large intermediates outside the repository.
