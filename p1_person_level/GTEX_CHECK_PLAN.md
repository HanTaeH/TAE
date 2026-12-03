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
