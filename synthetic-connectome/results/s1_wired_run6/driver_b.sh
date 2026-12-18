#!/bin/bash
cd /home/claude/hb/synthetic-connectome/results/s1_wired_run6
while [ $(ls done_*_8000 2>/dev/null | wc -l) -lt 8 ]; do sleep 30; done
V=$(python3 pick.py 2>pick.txt); echo $V >> pick.txt
for s in 0 1 2 3; do for c in h01 rewire_matched shuffle free; do echo "$V $c $s 16000"; done; done > jobs_b.txt
xargs -P 4 -L 1 ./run6.sh < jobs_b.txt
