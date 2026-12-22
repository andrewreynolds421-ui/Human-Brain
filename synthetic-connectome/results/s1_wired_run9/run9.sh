#!/bin/bash
# args: condition seed   run 9: MICrONS column wiring, two-word cue task, run 6 fix, 8 seeds, up to 32,000 batches with early stopping
cd /home/claude/hb/synthetic-connectome
OUT=results/s1_wired_run9
c=$1; s=$2
[ -f $OUT/done_${c}_${s} ] && exit 0
EARLY_STOP=8 Q_CONJ=1 SEP_CLIP=1 CUE_DETACH=1 RATE_FN=bounded Q_RESET=1 python3 -u scripts/wired_hippo.py --condition $c --seed $s --steps 32000 --store_from words --pretrain --cue_from cortex_then_recall --return_both --cue_aux 1 --mastery --answer_from recall --tag _r9 --out $OUT > $OUT/r9_${c}_s${s}.log 2>&1 && touch $OUT/done_${c}_${s}
