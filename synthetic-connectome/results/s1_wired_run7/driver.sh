#!/bin/bash
cd /home/claude/hb/synthetic-connectome/results/s1_wired_run7
while [ $(ls /tmp/p7/s1h_*_conj_s100.json 2>/dev/null | wc -l) -lt 2 ]; do sleep 30; done
xargs -P 2 -L 1 ./run7.sh < jobs.txt
