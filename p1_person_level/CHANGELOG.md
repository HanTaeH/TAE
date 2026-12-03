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
  The anchor was chosen with knowledge of SEA-AD: CIRBP was the second strongest gene against the response
  (exploratory result 6) and RBM3 is the other well-known cold-inducible gene. The 200 genes and their
  signs come from GTEx alone, the choice of anchor does not. The overlap of this score with the response
  in SEA-AD (0.81) is therefore not an independent confirmation; what GTEx adds is that the genes around
  the anchor form a person-level axis, shared by brain and other organs, in donors recruited without
  regard to dementia.
- `axis_share.py`: the partial correlation of the response with dementia written as the sum of two
  contributions, one from the part of the response predicted by the axis score and one from the rest
  (exact split on rank residuals), with the share of the response variance in the axis part and a donor
  bootstrap. Added because a partial correlation given a covariate that overlaps with the response cannot
  be read as "what the covariate explains". The fall predicted from the overlap with the response alone
  matches the random signed sets (median overlap 0.30: predicted 0.36, observed median 0.37; largest
  overlap 0.77: predicted 0.25, lowest observed 0.23) and the GTEx-defined score (0.23 against 0.23).
- Correction of an earlier statement. The first report said that the dementia association of the response
  is not carried by the person-level axis, because adding four marker values (1 to 11 genes each) to set A
  lowered the partial correlation only from 0.38 to 0.32. That reading was wrong. A partial correlation
  given a covariate that takes most of the response variance stays high even when most of the association
  runs through that covariate, because what remains is divided by a smaller variance. Written as
  contributions (`axis_share.py`, set A), the 0.377 is 0.215 from the part predicted by the four markers
  plus 0.162 from the rest. With the axis measured by the 200 GTEx-defined genes it is 0.249 (95%
  bootstrap interval 0.07 to 0.42) plus 0.128 (-0.00 to 0.26): 66% of the association (61 to 71% over the
  six variants of the score) in a part that holds 65% of the response variance. The association is spread
  over the response in proportion, neither concentrated in the axis nor apart from it. Under sets B and C
  the split is 0.197 plus 0.043 and 0.178 plus 0.020, with intervals that include 0 for both parts. The
  axis score itself goes with dementia (0.31, p 0.011), and given the response nothing of that is left
  (0.01). The statement is withdrawn: about two thirds of the dementia association runs through the axis,
  and what lies outside it (0.13) is at the border of detection in this sample.

## 2026-12-03 (night): literature check and the published fever genes (exploratory)

After the GTEx check the literature on the state before death and post-mortem brain expression was read
(the results document lists each source and how much of it was read). Two points bear on this study.

- Dai et al. 2021 (Front Neurosci 15:614142) compared ROSMAP bulk brain expression by the recorded
  terminal state. Fever had the largest footprint (344 genes), and eleven genes stayed associated with
  fever after correction for cell-type proportions, CIRBP and RBM3 among them. That study did not look at
  a person-level response, at other tissues or at dementia (neuropathology was regressed out beforehand).
- The preprint replicated here reports that a proteostasis and cellular-stress program goes with higher
  pathology-adjusted responses, and the atlas paper of the same group (medRxiv 2024.10.31.24316513) lists
  CIRBP as the gene with the largest variation across diagnosis. Neither mentions the state before death
  in the parts that were read.

Analysis added (in no plan, reported as such):

- `fever_genes.py`: position of the eleven published fever genes (a) among all genes ranked by their
  correlation with the response in SEA-AD and (b) among all genes ranked by their correlation with the
  CIRBP and RBM3 anchor across GTEx donors (cortical tissues), against 100,000 random gene sets matched
  by the number of subclasses in which a gene is measured (a) or by expression decile (b). No direction
  is tested, because the paper gives none.
  Result: in SEA-AD all nine genes with a value lie in the outer tenths (random sets: 1.8 on average,
  none of 100,000 with nine); CIRBP and RBM3 at the bottom, the seven others in the top tenth. In GTEx
  eight of the nine other genes lie in the bottom tenth of the correlation with the anchor (random sets:
  1.4 on average, one of 100,000 with eight); the ninth, NQO1, is at the 17th percentile.
  The tenth was chosen after a first look at the positions. With the outer twentieths or fifths, and with
  a statistic that has no threshold (mean distance of the rank percentile from the middle), the result is
  the same (p between 0.00001 and 0.004 over all twelve combinations).
  Limits: the gene list was copied from the text of the paper; the direction of each gene with fever is
  not given there, and the full list (its Supplementary Table 2) was not obtained. FKBP4 and STIP1 are
  also in the heat-shock set of `programs.py`, which was written down after exploratory result 6; the
  other fever genes are in no marker set of this study. Five of the seven genes other than CIRBP and RBM3
  are measured in only one to three of the 20 SEA-AD subclasses. Neither SEA-AD nor the open GTEx files
  hold a record of fever, so the link between the axis and body temperature stays indirect.
