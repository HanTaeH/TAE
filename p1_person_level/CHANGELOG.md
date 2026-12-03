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
- Note on Null 1c (added 2026-12-04, when the manuscript was drafted). The reason given above, that the
  agreement of Nulls 1a and 1b across cell types is "zero by construction", was too strong. Independent
  random gene sets still share person-level variation: across cell types Null 1a gives 0.16 to 0.25 and
  Null 1b 0.21 to 0.28 (medians, `response.json`). What holds is that 1a and 1b are not a reference for
  the agreement between cell types of one shared direction; Null 1c is.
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

## 2026-12-03 (night): time of day in GTEx (addendum of GTEX_CHECK_PLAN.md, written first: commit ba32b1b)

Planned part (`gtex_daytime.py`, T1 and T2 of the addendum, run as planned).

- Estimate of the internal time. In the plane of the first two components of the eleven reference genes
  (51% and 15% of their variance in the fast deaths; 4,031 samples of 925 donors, seven tissues other than
  brain) the genes peak in the order known for the mammalian clock: ARNTL 0, NPAS2 1.7, NR1D1 7.6,
  NR1D2 10.2, DBP 10.4, TEF 11.0, CIART 11.1, PER3 12.0, CRY2 13.7, PER2 14.2, CRY1 19.0 hours after the
  ARNTL peak, and in every tissue. Only "NR1D1 before PER2" was used to orient the plane; check (a) is
  passed by all other genes. Check (b): mean cosine between the phase of a tissue and the phase from the
  other tissues of the donor 0.65 in the fast deaths (donors shuffled within tissue: at most 0.06).
  Check (c): split-half agreement 0.74. Check (d): the donor vectors do not form a ring (20% within half
  the root-mean-square length, 22% for a normal cloud); the strength of the rhythm differs between donors,
  and the phase of a donor near the centre is poorly determined. The third component has the same sign for
  ten of the eleven genes (a common factor) and is not part of the plane.
- Phase by death class. Uniform over the cycle in the fast deaths (mean resultant length 0.06, p 0.39), but
  concentrated in the slow (0.44), intermediate (0.37) and ventilator deaths (0.36), near the ARNTL peak.
  Either these deaths cluster in time or the clock genes themselves are disturbed there; the phase is not
  read as a time of day outside the fast deaths.
- The axis against the internal time in the fast deaths (224 brain donors with a phase). Share of the
  variance of the signature score in the first harmonic 0.127 (permutation p 0.0001; random signatures:
  median 0.022, 95th percentile 0.070, one of 1,000 higher). CIRBP 0.139, heat-shock set 0.121, RBM3 0.056.
  The signature and the heat-shock set peak together (23.5 and 22.6 hours after the ARNTL peak), CIRBP half
  a cycle away (11.6). With the rough correction for the error of the phase 0.146 (0.125 observed in the
  donors with four or more tissues); in the half of the donors with the longer vector 0.205.
- Spread. Standard deviation of the score, slow over fast: 2.54 before and 2.67 after the harmonic of the
  fast deaths is removed.

Outcome under the reading rules of the addendum:

- "The axis follows the time of day": met.
- "The time of day is the larger part of the axis in sudden deaths": not met (0.13 to 0.20, far below 0.5).
- "The wider spread in slow deaths is not the time of day": met.

Added after the first run (reported as such):

- Other ways to estimate the phase (plane from all samples, values centred per sample, unit vectors, PER1
  added, at least three tissues): share 0.115 to 0.124. One tissue alone: 0.025 (lung) to 0.126 (tibial
  nerve). Ratio of the standard deviations after removal 2.1 to 3.2 in every variant.
- Tissue by tissue (fast deaths). The heat-shock set follows the donor phase in every brain tissue (share
  0.06 to 0.15, median 0.11, peak 21 to 23.5 hours after the ARNTL peak) and hardly in the other organs
  (median 0.02; skeletal muscle with 0.14 is the exception). With a phase estimated without the brain this
  reproduces the published statement that the heat-shock rhythm is strongest in brain. The signature:
  median 0.08 in the brain tissues, 0.02 in the other organs.
- The clock genes of the brain itself do not form a clean cycle (ARNTL and NPAS2 lie a quarter of a cycle
  from the other genes instead of half a cycle, CRY1 outside the plane). A phase from them agrees only
  weakly with the phase from the other organs (mean cosine 0.15; shuffled, 95th percentile 0.08) and is
  not used.
- One program or two. In the fast deaths the daily share of the mean of CIRBP and RBM3 (0.111) falls to
  0.010 after the signature (computed without CIRBP) is removed, and that of the signature (0.126) to 0.025
  after the mean of CIRBP and RBM3 is removed (the two correlate at -0.80). For the heat-shock set, which
  is tied less tightly to the other two (r about 0.4), 0.05 to 0.06 of 0.121 is left, about what two equally
  noisy readouts of one factor with that correlation would leave (0.05). The daily variation runs along
  the axis; it is not a separate signal in a few genes.

Added when the result was written up (key `brain_clock_genes_against_phase_fast`; the planned numbers and
the additions above are unchanged by the rerun):

- Is the estimated phase a time for the brain as well? In the fast deaths (224 donors) each of the eleven
  clock genes of the brain (donor mean over the brain tissues) follows the phase from the other organs:
  share of its variance in the first harmonic 0.11 (NPAS2) to 0.56 (CIART), median 0.36. The genes peak in
  the same order as in the other organs and a median of 2.2 hours later (range -0.3 to 3.8; the other
  organs measured the same way, each against the phase from the donor's remaining organs). The agreement
  with the peaks known from the other organs is present along the ARNTL axis (6.2; phases shuffled among
  the donors, 95th percentile 0.85) and a quarter of a cycle away (0.77; 0.35), p 0.0005 each, and stays
  when the signature score is removed from the genes first (5.5 and 0.76). A state that only shifts the
  clock genes along the ARNTL axis could not give the second part. This qualifies the bullet above on the
  clock genes of the brain: a plane built from the brain alone is not the cycle (and is not used), but the
  clock genes of the brain do follow the phase from the other organs.
- Bound for the error of the phase. An error of the phase lowers the share of every variable that follows
  the cycle by the same factor, and no true share exceeds 1. The largest share of a clock gene of the brain
  (0.56) is therefore a lower bound of that factor, and the share of the signature (0.127) is at most 0.23
  in terms of the cycle that the clock genes of the brain follow. Together with the planned correction
  (0.15) and the half of the donors with the longer vector (0.20): 0.13 observed, 0.15 to 0.23 after
  allowing for the error of the phase. The reading rule "larger part in sudden deaths" stays not met.

Reading aids (arithmetic on the values above and one published anchor; not further results):

- Clock time. The analysis assigns none. Talamanca et al. 2023 give 10 a.m. for the peak accumulation of
  the targets of CLOCK:BMAL1. Here NR1D1, NR1D2, DBP, TEF, CIART, PER3 and PER2 peak 7.6 to 14.2 (mean 10.9)
  hours after the ARNTL peak in the other organs. On this rough anchor the heat-shock set of the brain
  tissues (20.9 to 23.5, median 22.3 hours after the ARNTL peak) peaks at about 9.30 p.m. (8 to 10.30 p.m.
  over the tissues); with CRY1 and CRY2 counted among the targets (mean 12.1) at about 8.15 p.m. The paper
  reports "between 8 and 10 p.m." for the heat-shock genes in brain tissues.
- Slow against fast deaths. The variance of the score in the slow deaths is 6.5 times that in the fast
  deaths (ratio of the standard deviations 2.54). A cycle of the amplitude seen in the fast deaths (0.13 to
  0.23 of their variance) would be 2 to 4% of the variance in the slow deaths if the deaths are spread
  evenly over the day, and at most twice that for any other spread over the day. This does not depend on
  the phases estimated in the slow deaths.

Limits: the internal time is estimated, not recorded, and its error is known only from the agreement
between tissues and from the clock genes of the brain; a first harmonic is assumed; the correction for the
error of the phase assumes independent errors in the two halves; the temperature rhythm of a donor need
not have followed the clock (illness, unusual hours), and such variation would count here as not daily.
What the larger part of the axis is (the part that does not follow the time of day, and that widens in
slow deaths) is not shown by this analysis.

## 2026-12-04: comparison with experiments that changed the temperature (exploratory; plan in `TEMPERATURE_PLAN.md`, written first: commit 775b854)

Scripts `recount_catalog.py` (screen of the 18,918 human and mouse studies of recount3 by their metadata),
`temperature_design.py` (runs of each contrast, from the metadata), `temperature_signatures.py` (readouts A,
B and D), `temperature_seaad.py` (readout C), `temperature_markers.py` (description, added after the
results). Outputs in `results/temperature/`. 24 contrasts from 18 studies (ten human, eight mouse); candidate pool 5,105 genes, of
which 211 are removed in the strict version (axis signature, CIRBP, RBM3, heat-shock set, fever genes).
The plan was followed without change. The two loadings of the axis (SEA-AD, GTEx) correlate at 0.47 over
the pool (0.44 without the removed genes), which is why both were required.

Check of the experiments (rule 1). All temperature contrasts pass: CIRBP or RBM3 falls at the warmer
temperature (percentile of d: T1 RBM3 0.009; T2 CIRBP 0.0001; T3 RBM3 0.018; T4 CIRBP 0.053, RBM3 0.054 and
heat-shock genes 0.999; T5 CIRBP 0.001 and heat-shock genes 1.000), and the heat-shock genes are at the top
in H1 to H4 (0.996 to 1.000). Not valid: X2 (sleep deprivation; CIRBP 0.075, RBM3 0.088), C6 and C6b
(corticosterone in the arcuate nucleus; glucocorticoid markers 0.64 and 0.86) and C3b (tunicamycin after
135 min; ER-stress markers 0.39). The glucocorticoid class therefore rests on C5 alone.

Result by the rules fixed in advance (delta = mean loading of the up genes minus that of the down genes;
SEA-AD loading, then GTEx loading; strict version; p against 10,000 matched random signed sets):

- Rule 2, mild range in cell culture: **not met; no consistent direction.** T3 (0.180, p 0.0001; 0.133,
  p 0.0001) and T4 (0.109, p 0.001; 0.321, p 0.0001) are positive in both loadings; T2 is positive and not
  significant (0.026, p 0.24; 0.055, p 0.054); T1 is negative (-0.102, two-sided p 0.012; -0.068, p 0.12).
  In the full version T2 joins the positive contrasts (0.075, p 0.032; 0.107, p 0.002) and T1 stays negative
  (-0.158; -0.091), so the rule is not met there either.
- Rule 3, more than other stresses: **not met.** Median delta of T1 to T4 0.067 and 0.094. Median absolute
  delta of the comparison classes: hypoxia 0.172 and 0.097, ER stress 0.041 and 0.022, glucocorticoid (C5)
  0.051 and 0.102, inflammation 0.076 and 0.022. Hypoxia is larger in both loadings, glucocorticoid in the
  GTEx loading, inflammation in the SEA-AD loading. The two hypoxia experiments point in opposite
  directions in the SEA-AD loading (cortical spheroids -0.171, astroglial cells 0.173, each p 0.0001
  two-sided), so "hypoxia" has no single direction either.
- Rule 4, heat shock: **not met.** Only H3 is positive in both loadings (0.193 and 0.215). H1 and H2 are
  positive in the GTEx loading alone (0.132 and 0.172; SEA-AD 0.002 and 0.016), H4 is small (0.058, p 0.039;
  0.039, p 0.097). H3 shares its three control samples with C3b (tunicamycin at the same time point, where
  the drug had not yet moved its markers): the d of H3 and C3b correlate at 0.63 and C3b gives 0.174
  (p 0.0001) in the SEA-AD loading and 0.072 (p 0.035) in the GTEx loading. In the SEA-AD loading the
  agreement of H3 can therefore not be put down to heat.
- Rule 5, described and not counted. T5 (hypothalamus of mice kept at 36 against 25 degrees): 0.242
  (z 6.2) and 0.435 (z 12.2), the largest delta of the 24 contrasts in both loadings; pituitary and mammary
  gland of the same mice 0.217 and 0.340, 0.182 and 0.290. X1 (37 against 4 degrees): 0.019 (p 0.49) and
  0.240 (z 6.3). X2 (not valid): 0.072 (p 0.021) and 0.105 (p 0.001).
- Rule 6, donor level. GTEx (382 donors; a random signed set correlates with the axis score at up to 0.24
  to 0.43 at its 95th percentile): beyond the random sets in the expected direction are, of T1 to T4, only
  T4 (r 0.57 with the axis score, p 0.005; -0.51 with the mean of CIRBP and RBM3, p 0.007; ratio of the
  standard deviation in slow to fast deaths 1.85, p 0.005; T1 -0.30, T2 0.11, T3 0.23). T5: 0.70 (p 0.002),
  -0.58 (p 0.001), ratio 1.78 (p 0.005); pituitary 0.60, -0.57, 2.28 (p 0.001); mammary gland 0.62, -0.53,
  1.92 (p 0.001). Of H1 to H4: H2 (0.32, p 0.029) and H3 (0.45, p 0.043). Of the valid comparison
  contrasts: C2 (0.53, p 0.008) and C5 (0.37, p 0.047). The axis score itself: ratio 2.40, correlation
  with the anchor -0.82.
  SEA-AD (80 donors; random signed sets correlate with R between -0.63 and 0.66 at their 5th and 95th
  percentile): beyond the random sets are T5 (0.76, p 0.013), its two other tissues (0.76 and 0.70) and C2
  (0.68, p 0.043); T1 to T4 give -0.50, 0.20, 0.62 (p 0.066) and 0.41. The axis signature as positive
  control: 0.88. The association with dementia is not interpreted because rule 2 is not met; for the
  record, the partial correlation of the score with dementia (set A) is 0.24 to 0.27 for T4 and the three
  tissues of T5 and none exceeds the random sets (95th percentile of the absolute value 0.29; axis
  signature 0.32, p 0.023).
- Readout D, agreement between experiments. The d of the four mild-range experiments correlate at -0.05 to
  0.17 with each other (median 0.05), those of the four heat-shock experiments at -0.22 to 0.14. Only the
  three tissues of the mice of T5 agree (0.35 to 0.41). Beyond the markers there is no temperature program
  that these experiments share.
- Variants. 50 or 200 genes per side and random sets matched also by gene length leave every reading
  above unchanged (`temperature.json`).

Reading.

1. The comparison does not turn the temperature reading of the axis from an inference into a finding.
   Signatures of temperature from cell culture do not line up with the axis in one direction, and
   signatures of other stresses line up as much. Of the eight counted temperature contrasts three are
   positive in both loadings (T3, T4, H3), and for H3 a contrast without heat does the same.
2. This is not evidence against temperature either. The experiments do not agree with each other beyond
   the markers, so the signature of one cell type is a weak instrument for a brain.
3. The tissues of an animal kept in heat resemble the axis more than any other contrast, at the gene level
   and in the donors of both cohorts, including the wider spread in slow deaths. In these tissues the
   heat-shock genes, the glucocorticoid markers (percentile 0.98 in hypothalamus, 0.99 in mammary gland)
   and the immediate-early genes (0.99) are at the top together and CIRBP is at the bottom
   (`temperature_marker_percentiles.csv`, looked at after the results). This is the state of a whole
   animal under heat, not a change of temperature alone, and it is one study (16 animals, three tissues
   of the same animals).
4. For the wording of the paper: the axis is shared across the body and its markers are temperature
   related; it is closest to the state of tissues in an animal under heat; it is not the response of cells
   to temperature as such, and hypoxia can produce the same agreement in some cells.

Limits beyond those of the plan: the p values against random gene sets are too small where genes are
correlated (the comparison contrasts reach |z| of 4 to 5 against the same reference, which is the scale to
judge the temperature contrasts by; only T4 and the tissues of T5 in the GTEx loading, z 8 to 12, lie
clearly outside it); statements that a contrast is "the largest" are descriptions made after the results.
