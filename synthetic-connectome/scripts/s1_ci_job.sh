#!/bin/bash
# One S1 network on a GitHub machine (or anywhere): s1_ci_job.sh <run8|run9|run10> <condition> <seed>
# Same settings as results/s1_wired_run8/run8.sh and results/s1_wired_run9/run9.sh, but path-independent.
set -u
cd "$(dirname "$0")/.."
run=$1; c=$2; s=$3
case $run in
  run8) OUT=results/s1_wired_run8; TAG=_r8;;
  run9) OUT=results/s1_wired_run9; TAG=_r9;;
  run10) OUT=results/s1_wired_run10; TAG=_r10;;
esac
mkdir -p $OUT
[ -f $OUT/done_${c}_${s} ] && exit 0
EARLY_STOP=8 Q_CONJ=1 SEP_CLIP=1 CUE_DETACH=1 RATE_FN=bounded Q_RESET=1 python3 -u scripts/wired_hippo.py \
  --condition $c --seed $s --steps 32000 --store_from words --pretrain --cue_from cortex_then_recall --return_both \
  --cue_aux 1 --mastery --answer_from recall --tag $TAG --out $OUT > $OUT/${run#run}_${c}_s${s}.log 2>&1 \
  && touch $OUT/done_${c}_${s}
