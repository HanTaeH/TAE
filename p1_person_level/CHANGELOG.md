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
