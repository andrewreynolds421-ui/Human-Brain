#!/bin/bash
# args: variant condition seed steps   (variant: clip = SEP_CLIP; detach = CUE_DETACH+SEP_CLIP; base = run 5 set-up)
cd /home/claude/hb/synthetic-connectome
OUT=results/s1_wired_run6
v=$1; c=$2; s=$3; n=${4:-8000}
[ -f $OUT/done_${v}_${c}_${s}_$n ] && exit 0
case $v in clip) X="SEP_CLIP=1";; detach) X="SEP_CLIP=1 CUE_DETACH=1";; base) X="";; esac
env $X RATE_FN=bounded Q_RESET=1 python3 -u scripts/wired_hippo.py --condition $c --seed $s --steps $n --store_from words --pretrain --cue_from cortex_then_recall --return_both --cue_aux 1 --mastery --answer_from recall --tag _${v}_n$n --out $OUT > $OUT/${v}_${c}_s${s}_n$n.log 2>&1 && touch $OUT/done_${v}_${c}_${s}_$n
