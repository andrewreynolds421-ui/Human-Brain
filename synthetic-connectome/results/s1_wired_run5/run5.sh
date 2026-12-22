#!/bin/bash
# args: condition seed
cd /home/claude/hb/synthetic-connectome
OUT=results/s1_wired_run5
[ -f $OUT/done_$1_$2 ] && exit 0
RATE_FN=bounded Q_RESET=1 python3 -u scripts/wired_hippo.py --condition $1 --seed $2 --steps 8000 --store_from words --pretrain --cue_from cortex_then_recall --return_both --cue_aux 1 --mastery --answer_from recall --tag _B --out $OUT > $OUT/B_$1_s$2.log 2>&1 && touch $OUT/done_$1_$2
