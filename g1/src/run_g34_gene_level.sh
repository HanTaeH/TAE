#!/bin/bash
# Follow-ups 3-4: gene-level competitive test (gene_level_test.py) for stenosis, dorsalgia and controls,
# European cohorts with EUR LD scores and MVP African-ancestry GWAS with AFR LD scores.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); PY=/tmp/claude-0/venv/bin/python; T=/tmp/claude-0/g1work; O=$T/g3; mkdir -p $O; cd $O
GS="$T/v3/genesets_v3.tsv $T/limall/genesets_limall.tsv"; G=$T/exp3/ref/genes_hg19.tsv
for f in $T/v2/traits/EURmeta.SPINSTENOSIS $T/v2/traits/fg.SPINSTENOSIS $T/v2/traits2/MVP_EUR.SPINSTENOSIS $T/v2/traits2/ukbb.SPINSTENOSIS \
         $T/v2/traits2/noFGmeta.SPINSTENOSIS $T/v2/traits/EURmeta.DORSALGIA $T/v2/traits2/fg.DORSALGIA $T/v2/traits2/MVP_EUR.DORSALGIA \
         $T/v2/traits2/ukbb.DORSALGIA $T/v2/traits/fg.F5_DEPRESSIO $T/exp5/traits/fg.PAIN $T/exp5/traits/fg.M13_ARTHTROSIS_COX_PRIM_HIPSURG; do
  t=$(basename $f); [ -s $t.tsv ] || $PY -I $HERE/gene_level_test.py $f.sumstats.gz $T/exp1/ld/EUR.l2.ldscore.gz $G $t.tsv $GS
done
for t in M13_SPINSTENOSIS M13_DORSALGIA; do
  [ -s MVP_AFR.$t.tsv ] || $PY -I $HERE/gene_level_test.py $T/exp1/$t.MVP_AFR.sumstats.gz $T/exp1/ld/AFR.l2.ldscore.gz $G MVP_AFR.$t.tsv $GS
done
echo done > g34.done
