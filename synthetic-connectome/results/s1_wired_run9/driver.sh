#!/bin/bash
# start run 9 when run 8's job queue is finished
cd /home/claude/hb/synthetic-connectome/results/s1_wired_run9
while [ $(ls ../s1_wired_run8/done_* 2>/dev/null | wc -l) -lt 48 ]; do sleep 60; done
xargs -P 4 -L 1 ./run9.sh < jobs.txt
