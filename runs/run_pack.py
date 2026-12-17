#!/usr/bin/env python3
"""Run one or more VEGA jobs side by side on one GitHub machine (Stage 116).

The workflow hands this script the jobs of one machine in PACK_JSON (a list of jobs.json entries). Each job gets
its own output folder /tmp/out/<name> (resuming from runs/<name>/*.ckpt or testing runs/<name>/*.pt, as before),
its share of the machine's cores (THREADS = cores // jobs unless the entry sets "threads"), and the same time limit.
A list of one job runs exactly as the old single-job step did (THREADS = all 4 cores).

Why: the networks are small, so one training process does not keep 4 cores busy (1 -> 2 threads gave only 1.4x
on the local 2-core machine). Several processes per machine finish more networks per hour, and the ~4 minutes of
setup (installing torch, unpacking the bundle) are paid once per machine instead of once per network.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

members = json.loads(os.environ["PACK_JSON"])
ws = os.environ["GITHUB_WORKSPACE"]
cores = os.cpu_count() or 4
share = max(1, cores // max(1, len(members)))
limit = int(os.environ.get("RUN_MINUTES", "330"))
procs = []
for m in members:
    out = f"/tmp/out/{m['name']}"
    os.makedirs(out, exist_ok=True)
    for pat in ("*.ckpt", "*.pt"):
        for f in glob.glob(f"{ws}/runs/{m['name']}/{pat}"):
            shutil.copy(f, out)
            print(m["name"], "resuming from" if f.endswith(".ckpt") else "testing the trained model", os.path.basename(f), flush=True)
    cmd = (f"{m.get('env', '')} QUESTIONS={m['questions']} BABI_OUT={out} BABI_DATA={out} EV_OUT={out} EV_DATA={out} "
           f"PYTHONPATH=. THREADS={m.get('threads', share)} timeout {limit}m "
           f"python scripts/{m.get('script', 'hippo_babi.py')} {m.get('flags', '')} --seed {m['seed']} > {out}/train.txt 2>&1")
    procs.append((m["name"], out, time.time(), subprocess.Popen(["bash", "-c", cmd], cwd="/home/claude/synthetic-connectome")))
    print("started", m["name"], "threads", m.get("threads", share), flush=True)
bad = 0
for name, out, t0, p in procs:
    rc = p.wait()
    open(f"{out}/exit.txt", "w").write(f"{rc}\n{(time.time() - t0) / 60:.1f} minutes on {len(members)}-job machine\n")
    print(name, "exit", rc, flush=True)
    bad += rc != 0
sys.exit(0)        # each job's own exit code is in its folder; the push step reports it per job
