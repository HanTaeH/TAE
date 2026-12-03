# Changes to the analysis plan

## 2026-12-03, before the full run (only a three-subclass debug run with 20 to 50 null draws had been seen)

- Section 4.4, added Null 1c. Null 1a and 1b draw an independent random gene set in every subclass, so
  their agreement across cell types is zero by construction and says nothing about claim (a) across cell
  types. Null 1c uses one random set of 500 genes (expressed in all primary subclasses) and one weight
  vector in every subclass (300 draws). It is used for section 5.3 only; the governing p of section 5.2 is
  unchanged.
- Section 5.5, composites instead of single covariates. CPS_Local tau and amyloid are monotone transforms
  of the AT8 and 6E10 areas (Spearman 0.97 to 1.00 within region), and the ordinal stages measure the same
  constructs, so a classical independent-error model on single covariates is not positive definite. The
  reliability correction is applied to domain composites built from two independent modalities (staging
  by the neuropathologist and image quantification): amyloid (Thal, CERAD, 6E10 area), tau (Braak, AT8
  area), TDP-43 (LATE stage, pTDP-43 area), alpha-synuclein (Lewy stage, aSyn area), and to neuron density
  (NeuN, three regions), CAA and arteriolosclerosis as single items (CAA and arteriolosclerosis correlate
  at -0.12 and do not form one construct). CPS amyloid and tau are left out of the composites because they
  repeat the quantitative areas. A second variant merges amyloid and tau into one AD composite, because
  two composites correlated at about 0.75 allow only reliabilities above that value. Covariate set C is
  unchanged for section 5.2.
- Section 5.5, the score. The correction uses the donor mean of the technical-only residual score, not the
  deviation R: R is a residual on the measured pathology and therefore correlates with the error of that
  measure, which the classical model does not allow. At reliability 1 this is the single-stage partial
  correlation of the score with dementia.
- Section 3, note: `NeuN positive fraction on FANS` in the release is the sorting plan (0.7 in most
  libraries), not a tissue measurement; it is not used as a neuron-loss covariate.
- Section 5.1, positive controls: of the listed genes only PEX6 passes the expression filter in most
  subclasses; the ranks of genes at known structural variants (17q21.31 inversion: KANSL1, ARL17A/B,
  LRRC37A; NAIP) are reported instead, as a description.

## 2026-12-03, after the full run (results seen)

- Section 5.2 is reported as planned: T1 is significant, T2 is not, so the fixed sequence stops at T2 and
  T3 is descriptive.
- Section 5.4, scale of CPS_Local. CPS_Local entered on its raw 0 to 1 scale while AT8 and 6E10 were
  z-scores within region, so the slopes and reliability corrections of that row were not comparable with
  the other two. It is now z-scored within region. The AT8 and 6E10 rows are unchanged to the last digit;
  the first output is kept as `debug/local_vs_person_before_fix.json` in the working directory.
- Exploratory analyses that are not in the plan and are reported as exploratory:
  - `systemic_state.py`: marker genes of temperature (CIRBP, RBM3, heat-shock set), osmolality,
    glucocorticoids and the clock, plus Hallmark oxidative phosphorylation and hypoxia. The sets were
    written down after CIRBP (second most negative of 5,679 genes) and heat-shock genes had been seen among
    the genes most associated with the response in section 5.7, and before any association of a marker
    with dementia was computed. No set was changed afterwards.
  - `axis_decomposition.py`: agreement after the donor value of a marker is removed from every cell, with
    300 random single genes as reference; correlation of the response with the person-level components of
    section 5.1; dementia association given set A plus one covariate or one group of covariates.

## 2026-12-03, external check in GTEx (exploratory; plan in `GTEX_CHECK_PLAN.md`, fixed before any GTEx expression value was read)

Changes to that plan, made after the first run:

- Normalization. Mitochondrial transcripts take 11 to 93% of TPM in the GTEx brain samples (median 58%),
  so plain TPM carries one factor common to all nuclear genes (random gene pairs correlated at 0.65).
  TPM is now rescaled to the sum over non-mitochondrial genes before the log. The first run is kept as
  `as_planned_tpm` in `gtex_axis.json`; the planned statistics barely differ (person share 0.70 against
  0.72, difference slow against fast 0.45 in both).
- G2a, coherence. The planned measure (correlation of the positive-set mean with the negative-set mean)
  is still ruled by a factor common to all genes of the universe (random pairs of sets: 0.96). It is
  reported as planned, with the same random reference, and next to it the variance of the signed score,
  which a common factor cannot produce.
- G2f. RBM3, HSPA1A and FKBP5 are measured in fewer than 15 SEA-AD subclasses; in GTEx they are read
  from the full gene list.

Outcome under the reading rules of the plan:

- "The axis is external and follows the manner of death": not met. The difference slow against fast is
  positive (0.45, permutation p 0.0004), but random signatures give differences of the same size
  (p 0.31), and the gene-wise concordance is 0.07 (p 0.51). By the rules this is "not supported".
- "The manner of death carries the agreement": not met (donor share 0.71 to 0.66 after removal; random
  signed sets 0.57 to 0.71).
- "The manner of death carries the dementia association": not met (0.377 to 0.357).

Analyses added after these results were seen (not in the plan, reported as such):

- `gtex_axis.py`: leading donor-level components of GTEx brain expression; correlation of the score
  between tissues for same-donor pairs that share no isolation or expression batch; spread of the donor
  score by death class (log ratio of standard deviations, same random reference). The spread was looked
  at because the Pearson and Spearman correlations of the score between organs differed, which pointed
  to a heavy-tailed score.
- `gtex_body.py`: the same signature in eight non-brain tissues of the same donors, with random
  signatures, with the death class removed, and with the covariance split into same-gene and cross-gene
  parts.
- `gtex_markers.py`: the marker sets of `systemic_state.py` (unchanged) against the signature score in
  GTEx; the signature is recomputed without the marker genes.
- `gtex_axis.py` and `gtex_reverse.py`: an axis defined in GTEx alone and carried to SEA-AD. Genes are
  ranked by their correlation, across GTEx donors (cortical tissues), with the mean of the two
  cold-inducible genes CIRBP and RBM3; the 100 genes that move most against them minus the 100 that move
  most with them form the score (CIRBP and RBM3 themselves left out). This definition (anchor, tissues,
  100 genes per side) was fixed before its result in SEA-AD was seen. After the first result the variants
  (50 or 200 genes per side, CIRBP or RBM3 alone, all 13 tissues) and a random reference for the dementia
  associations (300 random signed sets as covariate in place of the score) were added; all variants agree.
- Correction of an earlier statement. The first report said that the dementia association of the response
  is not carried by the person-level axis, because adding four marker values (1 to 11 genes each) to set A
  lowered it only from 0.38 to 0.32. With the axis measured by the 200 GTEx-defined genes the association
  falls to 0.23 under set A (p 0.052) and to 0.08 and 0.03 under sets B and C, lower than with 99% of the
  random signed sets, and the axis score itself goes with dementia (0.31, p 0.011). The statement is
  withdrawn: a large part of the dementia association is carried by the axis.
