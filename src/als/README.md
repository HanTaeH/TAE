# ALS subtype composition benchmark (follow-up to D1)

- `dancer.py` — Python re-implementation of DANCer (O'Neill et al. 2025 Cell Rep; github.com/mhammell-laboratory/DANCer, GPL-3.0, commit 5ae84a6). Model files in /mnt/project-files/als-data/dancer/. Column order checked against the 176 stored training eigengenes (TE/Glia/Ox = 42/28/106).
- `training_composition.py` — cell-type identity of the 40 WGCNA modules (SEA-AD MTG) and training-set logits. Inconclusive by design (modules share samples); kept as descriptive.
- `als_benchmark.py` — D1 tests on real cohorts: T1 composition share of logits, T2 module-membership null matched on expression decile x specificity, T3 composition-adjusted calls, T4 spike-in power, T5 survival (donor level), T6 spinal de novo NMF k=2 vs matched random genes. `--simulate` runs composition-only SEA-AD pseudo-bulk.

Data (user download, see /mnt/project-files/als-data/다운로드_목록.md): NYGC ALS Consortium counts (Zenodo 10.5281/zenodo.18989237) and metadata ST1/ST3 (Zenodo 10.5281/zenodo.20090702).
