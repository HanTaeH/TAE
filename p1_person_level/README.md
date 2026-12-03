# P1: person-level cellular response in the SEA-AD multiregion data

Independent replication and decomposition of the pathology-adjusted, person-level cellular response
reported by Dong et al. (2026 preprint, doi 10.21203/rs.3.rs-11296978/v1), in open data only.

- `ANALYSIS_PLAN.md`: plan fixed before the full run. `CHANGELOG.md`: every later change, with date and reason.
- `GTEX_CHECK_PLAN.md`: plan of the exploratory external check in GTEx, fixed before GTEx expression was read; its addendum on the time of day was written before any estimate of the time of day.
- `src/`: one script per analysis; each file starts with the question, the method and the inputs.
- `results/`: summary tables of the run of 2026-12-03 (the larger files are not in the repository).

## Data (open access)

- Pseudobulk h5ad per subclass and `Global_and_Local_CPS.20260105.csv` of the SEA-AD multiregion release of 2026-06-22.
- Quantitative neuropathology, nine region files:
  `https://sea-ad-quantitative-neuropathology.s3.amazonaws.com/full-tabular-data/<region>_all-values_aibs-ids_20250922.csv`
- Hallmark gene sets (MSigDB, symbols) for `programs.py`.
- GTEx v8 open-access files for the external check (`https://storage.googleapis.com/adult-gtex/`):
  `bulk-gex/v8/rna-seq/tpms-by-tissue/gene_tpm_2017-06-05_v8_<tissue>.gct.gz` (13 brain tissues, 8 other
  tissues), `annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt` (saved as
  `subj.txt`) and `..._SampleAttributesDS.txt` (saved as `samp.txt`).
- recount3 for the comparison with temperature experiments (`https://recount-opendata.s3.amazonaws.com/recount3/release/`):
  study lists, SRA metadata, gene sums and gene annotation of human (GENCODE v26) and mouse (GENCODE M23);
  downloaded by the scripts into `P1_RECOUNT`. Mouse genes are mapped to human with the HGNC table
  `https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt` (downloaded 2026-12-03).

## Run order

Environment variables: `P1_RAW` (folder with the h5ad files), `P1_AGG` (aggregates), `P1_OUT` (results),
`P1_QNP` (neuropathology csv files), `P1_CPS` (CPS file), `P1_GMT` (Hallmark gmt). Run from one working
directory with `PYTHONPATH=src`.

| Step | Script | Plan section | Output folder |
|---|---|---|---|
| 1 | `aggregate.py` | 3 | `P1_AGG` |
| 2 | `person_share.py` | 4.1, 5.1 | `person_share/` |
| 3 | `response.py main` | 4.2 to 4.4, 5.2, 5.3 | `main/` |
| 4 | `local_vs_person.py main` | 5.4 | `local_vs_person/` |
| 5 | `measurement_error.py main` | 5.5 | `measurement_error/` |
| 6 | `histology.py main` | 5.6 | `histology/` |
| 7 | `programs.py main` | 5.7 | `programs/` |
| 8 | `robustness.py` | 5.8 | `robustness/` |
| 9 | `systemic_state.py main`, then `axis_decomposition.py main` | exploratory | `systemic_state/` |
| 10 | `gtex_prepare.py <downloads> <P1_GTEX>`, `gtex_prepare.py <downloads> <P1_GTEX_BODY> body` | GTEx plan, data | `P1_GTEX`, `P1_GTEX_BODY` |
| 11 | `gtex_axis.py` | GTEx plan G1, G2 | `gtex/` |
| 12 | `gtex_reverse.py main` | GTEx plan G3 | `gtex/` |
| 13 | `gtex_body.py`, `gtex_markers.py` | exploratory | `gtex/` |
| 14 | `axis_share.py` | exploratory | `gtex/` |
| 15 | `fever_genes.py` | exploratory | `gtex/` |
| 16 | `gtex_daytime.py` | GTEx plan, addendum T1 and T2 | `gtex/` |
| 17 | `recount_catalog.py` | temperature plan, data | `P1_RECOUNT`, `temperature/` |
| 18 | `temperature_design.py` | temperature plan, data | `temperature/` |
| 19 | `temperature_signatures.py` | temperature plan, readouts A, B, D | `temperature/` |
| 20 | `temperature_seaad.py main`, `temperature_markers.py` | temperature plan, readout C; description | `temperature/` |

Steps 4 to 9 read the outputs of step 3; step 9 also reads those of steps 2 and 7. Steps 11 to 13 read the
gene table of step 7 and the arrays of step 10 (`P1_GTEX`, `P1_GTEX_BODY`); step 12 also needs steps 3 and 9,
step 13 needs step 11, step 14 needs steps 9 and 12, step 15 needs steps 7 and 10, step 16 needs steps 7, 10 and 13. Steps 17 to 20 run in this order; step 19 needs steps 7, 10 and 11, step 20 needs steps 3 and 19; the files of recount3 are downloaded data, so these steps are run with `python -I` and the `src` folder put on the path by hand. `GTEX_CHECK_PLAN.md` holds the plan of the external check. `TEMPERATURE_PLAN.md` holds the plan of the comparison with temperature experiments (variable `P1_RECOUNT`: cache folder). All random draws use the
seed in `common.py`.
