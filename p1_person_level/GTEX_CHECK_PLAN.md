# External check of the person-level axis in GTEx (exploratory)

Written 2026-12-03, after the first results of the main analysis and before any GTEx expression value was
read. Only the GTEx annotation files had been opened (to count donors per death class). This check is not
part of the pre-specified analysis plan; it tests one hypothesis raised by exploratory result 6.

## Hypothesis

The person-level axis that carries most of the consensus response in SEA-AD (low CIRBP, high osmotic,
heat-shock and glucocorticoid-response genes) reflects the state of the body before death (length of the
terminal phase, fever, dehydration, stress), not a response to brain pathology. If so, an independent
cohort without dementia should show the same axis, shared across brain regions of a person and related to
the manner of death.

## Data

GTEx v8 open-access files: gene TPM by tissue for the 13 brain tissues (2,642 samples, 382 donors), sample
attributes (RIN, total ischemic time, collection site), subject phenotypes (sex, 10-year age bracket, Hardy
death classification). No controlled-access file is used.

- Expression: log2(TPM + 1); genes with TPM >= 1 in at least 20% of the samples of the tissue; genes
  matched to SEA-AD by symbol; mitochondrial and the sex genes of the main analysis removed.
- Adjustment (within tissue): RIN, ischemic time and its square, age (bracket midpoint), sex. Residuals are
  standardized per gene within tissue. The death class is never part of the adjustment.
- Death class: fast (Hardy 1 or 2; 229 donors), intermediate (3; 33), slow (4; 100), ventilator (0; 20).
  Primary contrast: slow against fast. Secondary: trend fast, intermediate, slow; ventilator against fast.
- Cortical tissues (closest to the SEA-AD regions): Cortex, Frontal Cortex (BA9), Anterior cingulate (BA24).

## G1. Signature carried from SEA-AD to GTEx

From `programs/gene_correlation_with_response.csv.gz`: genes measured in at least 15 subclasses; the 100
genes with the highest and the 100 with the lowest mean correlation with the response (each gene's own
subclass left out). Score of a sample = mean standardized residual of the positive genes minus that of the
negative genes. Donor score = mean over the donor's tissues. Sensitivity: 50 and 200 genes per side; all
genes weighted by the mean correlation.

## G2. Tests in GTEx

a. Coherence: correlation across samples, within tissue, between the positive-set mean and the negative-set
   mean (an axis predicts a negative value).
b. Person level: ICC(1) of the sample score across the tissues of a donor (donors with at least 2 tissues);
   correlation of the score between tissue pairs.
c. Death class: standardized difference of the donor score, slow against fast (prediction: higher in slow
   deaths), p from 10,000 permutations of the death class over donors; trend; ventilator against fast.
d. Gene-wise concordance: Spearman correlation over genes between the SEA-AD mean correlation with the
   response and the GTEx standardized difference slow against fast (donor means over cortical tissues);
   null from 1,000 permutations of the death class over donors.
e. Reference for a, b, c: 1,000 random signatures of the same size, each gene matched to a signature gene
   by decile of mean expression. Empirical p of the observed value within this reference.
f. Single genes: CIRBP, RBM3, SLC5A3, HSPH1, HSPA1A, FKBP5 (difference slow against fast).

Sensitivity: collection site added to the adjustment; marker scores of the main cell classes (neurons,
astrocytes, oligodendrocytes, microglia, endothelium) added; cortical tissues only; all 13 tissues.

## G3. Signature carried from GTEx to SEA-AD

Death-class signature: the 100 genes most increased and the 100 most decreased in slow against fast deaths
(donor means over cortical tissues), among genes measured in at least 15 SEA-AD subclasses. Secondary: the
same for ventilator against fast. The signature is scored in SEA-AD as the marker sets of
`systemic_state.py` (deviation per subclass, mean over CORE regions, consensus over subclasses).

- Person share of the score (ICC over CORE regions), correlation with the response computed without the
  subclass itself.
- Donor share of the agreement after the score is removed from every cell, against the same for 300 random
  signatures of the same size.
- Partial association of the score with dementia given sets A, B, C; association of the response with
  dementia given each set plus the score.

## Reading rules (fixed before the analysis)

- "The axis is external and follows the manner of death": G2c difference positive with permutation p < 0.05,
  empirical p < 0.05 within the random-signature reference, and G2d concordance positive with p < 0.05.
- "Not supported": G2c difference below 0.2 in absolute value, or opposite in sign, or inside the
  random-signature reference.
- "The manner of death carries the agreement": removal of the GTEx signature lowers the donor share of the
  agreement below the 5th percentile of the random signatures.
- "The manner of death carries the dementia association": adding the GTEx signature to set A lowers the
  partial correlation of the response with dementia by more than half (0.377 to below 0.19).
- Whatever the outcome, statements about cause stay conditional: GTEx has bulk tissue and whole-cell RNA,
  younger donors, and the open files give no body temperature, cause of death or agonal duration beyond the
  Hardy class; SEA-AD has no record of the manner of death.

## Addendum: time of day (written 2026-12-03, night, before any estimate of the time of day was computed)

Background. The literature check (CHANGELOG.md) found that in GTEx the heat-shock genes follow a daily
rhythm that is strongest in brain tissues and peaks near the daily maximum of body temperature, and that
the tissues of one donor share one internal time (Talamanca et al. 2023, Science,
doi 10.1126/science.add0846). The person-level axis of this study could therefore reflect the time of day
at death, the state before death (fever, hypothermia), or both. The open GTEx files hold no time of death.
Already seen when this was written: the correlations of the signature score with two sets of clock genes
in GTEx brain (-0.21 and +0.33, `gtex_markers.py`). Nothing else on the time of day had been computed.

T1. Internal time of a donor, estimated from tissues other than the brain (script `gtex_daytime.py`).

- Reference genes: ARNTL, NPAS2, NR1D1, NR1D2, DBP, TEF, CIART, PER2, PER3, CRY1, CRY2 (core clock genes
  and direct clock outputs). PER1 is left out because it is a direct glucocorticoid target and belongs to
  the glucocorticoid marker set of this study. No heat-shock or cold-inducible gene is in the list.
- Tissues: the non-brain tissues already prepared, without whole blood (several reference genes do not
  pass the expression filter there). Expression as everywhere in this check: TPM rescaled to the
  non-mitochondrial sum, residuals on RIN, ischemic time, age and sex, standardized per gene and tissue.
- Plane: principal components 1 and 2 of the reference genes over the pooled samples of the donors who
  died fast (Hardy 1 and 2), where the state before death interferes least. Every sample is projected on
  this plane, and each component is scaled to unit variance among the fast deaths.
- Donor vector: mean of the sample vectors over the tissues of the donor (at least two tissues). Its angle
  is the phase of the donor, its length a measure of confidence.
- Direction and origin: the direction of rotation is chosen so that NR1D1 peaks less than half a cycle
  before PER2; phase zero is the peak of ARNTL. No clock time is assigned.
- Checks of the estimate, none of which uses the axis:
  (a) the order of the other genes along the cycle against the order known in mammals (NR1D2, DBP, CIART,
      PER3 and TEF near NR1D1 and before PER2; CRY1 after PER2 and before ARNTL and NPAS2);
  (b) agreement between the phase of a tissue and the phase from the other tissues of the same donor (mean
      cosine of the difference), against donors shuffled within tissue;
  (c) the same agreement between two disjoint halves of the tissues of a donor, used below as the
      reliability of the donor phase;
  (d) ring or blob: share of the donor vectors within half the root-mean-square length (22% for a
      two-dimensional normal cloud; a cycle gives fewer).
  If (a) or (b) fails, the estimate is not used and that is the result.

T2. The axis against the internal time (brain donors with a phase).

- Scores: the donor score of the SEA-AD signature in GTEx brain (as in G1 and G2); secondary CIRBP, RBM3
  and the heat-shock set (donor means over the brain tissues).
- Quantity: share of the variance of the score explained by the first harmonic (cosine and sine of the
  donor phase), in fast deaths (primary) and in intermediate, slow and ventilator deaths. Permutation p
  from 10,000 shuffles of the phase among the donors of the class. Reference: the same share for 1,000
  random signatures matched by expression. Rough correction for the error of the phase: observed share
  divided by the square root of the split-half agreement of T1(c).
- Spread: ratio of the standard deviation of the score in slow over fast deaths (2.4 in G2) after the
  harmonic fitted in the fast deaths is removed from every donor.

Reading rules.

- "The axis follows the time of day": share in the fast deaths above the 95th percentile of the random
  signatures, with permutation p < 0.05.
- "The time of day is the larger part of the axis in sudden deaths": corrected share of 0.5 or more.
- "The wider spread in slow deaths is not the time of day": ratio of the standard deviations still 1.5 or
  more after the harmonic is removed.
- Limits that hold whatever the outcome: the internal time is estimated, not recorded; in slow deaths the
  clock genes themselves may be disturbed, so a relation between the axis and the estimated phase there
  cannot separate the time of day from the state before death.
