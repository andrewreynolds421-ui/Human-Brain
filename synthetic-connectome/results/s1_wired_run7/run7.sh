#!/bin/bash
# args: condition seed [steps]   harder cue (Q_CONJ) + run 6 fix (CUE_DETACH + SEP_CLIP), answer from the hippocampus
cd /home/claude/hb/synthetic-connectome
OUT=results/s1_wired_run7
c=$1; s=$2; n=${3:-8000}
[ -f $OUT/done_${c}_${s}_$n ] && exit 0
Q_CONJ=1 SEP_CLIP=1 CUE_DETACH=1 RATE_FN=bounded Q_RESET=1 python3 -u scripts/wired_hippo.py --condition $c --seed $s --steps $n --store_from words --pretrain --cue_from cortex_then_recall --return_both --cue_aux 1 --mastery --answer_from recall --tag _conj_n$n --out $OUT > $OUT/conj_${c}_s${s}_n$n.log 2>&1 && touch $OUT/done_${c}_${s}_$n
