#!/bin/bash
# Follow-up 5: is the dorsalgia brain-neuron signal back-specific or shared with pain in general?
# Remove a general-pain component from dorsalgia (GWAS-by-subtraction, adjust_multi.py) and rerun LDSC-SEG
# on atlas v3. COV=FGPAIN (FinnGen PAIN) or UKBANYPAIN (Pan-UKB 6159 'none of the above', sign is irrelevant
# for the Cholesky step). Output suffix _adj$COV.
set -euo pipefail
COV=${COV:?FGPAIN or UKBANYPAIN}
HERE=$(cd "$(dirname "$0")" && pwd); PY=/tmp/claude-0/venv/bin/python
W=/tmp/claude-0/g1work; O=$W/g5; LD=$W/exp1/ld/EUR.l2
T=$W/v2/traits; T2=$W/v2/traits2
mkdir -p $O/adj; cd $O
declare -A C=( [FGPAIN]=$W/exp5/traits/fg.PAIN.sumstats.gz [UKBANYPAIN]=$O/traits/ukb.PAIN_NONE.sumstats.gz )
declare -A F=( [fgDORS]=$T2/fg.DORSALGIA.sumstats.gz [mvpDORS]=$T2/MVP_EUR.DORSALGIA.sumstats.gz
  [ukbDORS]=$T2/ukbb.DORSALGIA.sumstats.gz [metaDORS]=$T/EURmeta.DORSALGIA.sumstats.gz
  [fgSTEN]=$T/fg.SPINSTENOSIS.sumstats.gz [metaSTEN]=$T/EURmeta.SPINSTENOSIS.sumstats.gz )
declare -A OUT=( [fgDORS]=fg.DORSALGIA [mvpDORS]=MVP_EUR.DORSALGIA [ukbDORS]=ukbb.DORSALGIA [metaDORS]=EURmeta.DORSALGIA
  [fgSTEN]=fg.SPINSTENOSIS [metaSTEN]=EURmeta.SPINSTENOSIS )
[ -s S_$COV.npz ] || $PY -I $HERE/mvldsc.py $LD.ldscore.gz $LD.M_5_50 S_$COV COV=${C[$COV]} $(for k in "${!F[@]}"; do echo $k=${F[$k]}; done)
for k in "${!OUT[@]}"; do
  o=adj/${OUT[$k]}_adj$COV.sumstats.gz
  [ -s $o ] || $PY -I $HERE/adjust_multi.py S_$COV.npz $k COV ${F[$k]} ${C[$COV]} $LD.ldscore.gz $o
done
V=$W/v3
X=$V/sldsc GENESETS=$V/genesets_v3.tsv B=/tmp/claude-0/venv/bin GENES=$W/exp3/ref/genes_hg19.tsv HM3=$W/exp3/ref/hm3.snps \
  NPROC=${NPROC:-1} R=${R:-/tmp/claude-0/ref} PATH=/tmp/claude-0/venv/bin:$PATH bash $HERE/run_sldsc_v3.sh adj/*_adj$COV.sumstats.gz
