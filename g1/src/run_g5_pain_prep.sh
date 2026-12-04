#!/bin/bash
# Follow-up 5 (pain in general vs back pain specifically): Pan-UKB EUR "pain types experienced in last month"
# (field 6159) by body site -> LDSC sumstats. "None of the above" (100) is used as an inverse any-pain trait.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); B=/tmp/claude-0/venv/bin
W=/tmp/claude-0/g1work/g5; REF=/mnt/project-files/g1-data/ref; S3=https://pan-ukb-us-east-1.s3.amazonaws.com/sumstats_flat_files
mkdir -p $W/traits; cd $W
while read -r tag code nc nt; do
  [ -s traits/ukb.$tag.sumstats.gz ] && continue
  curl -s --retry 4 $S3/categorical-6159-both_sexes-$code.tsv.bgz | zcat | $B/python -I $HERE/prep_panukb.py $REF/UKBB.EUR.rsid.l2.ldscore.gz $tag.prep.tsv.gz $nc $nt
  zcat $tag.prep.tsv.gz > $tag.prep.tsv
  $B/python -W ignore $B/munge_sumstats.py --sumstats $tag.prep.tsv --out traits/ukb.$tag --signed-sumstats BETA,0 --a1 A1 --a2 A2 > /dev/null
  rm -f $tag.prep.tsv $tag.prep.tsv.gz
done <<LIST
PAIN_BACK 4 106918 312670
PAIN_KNEE 7 89827 329761
PAIN_NECK 3 96309 323279
PAIN_HEAD 1 84036 335552
PAIN_NONE 100 168397 251191
LIST
echo done > prep.done
