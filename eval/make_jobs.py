#!/usr/bin/env python3
"""Prepare the battery as VEGA jobs: each suite's network is loaded and tested, never trained.

Each job is the suite's original training job with questions=0 (no training steps), INIT_PT pointing at the finished
network (the same warm start hippo_events.py always uses) and its own EV_TAG, so its output never collides with the
original run. This is how q129_before tested w130 (13 minutes on one machine).

    python eval/make_jobs.py --models runs [--suite stories] > battery_jobs.json  # runs/<model>/<file> for every suite (models/release.py fetch)
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--suite", help="only this suite")
a = ap.parse_args()
bat = json.load(open(os.path.join(HERE, "battery.json")))
models = os.path.abspath(a.models)
jobs = []
for suite, s in bat["suites"].items():
    if a.suite and suite != a.suite: continue
    pt = os.path.join(models, s["model"], s["file"])
    if not os.path.exists(pt): raise SystemExit(f"{suite}: missing {pt} (python models/release.py fetch --canonical)")
    env = re.sub(r"\bEV_TAG=\S+", "", s["env"]).strip()
    jobs.append(dict(name="eval_" + suite, script=s["script"], flags=s["flags"], seed=s["seed"], questions=0,
                     env=f"{env} EV_TAG=eval_{suite}_ INIT_PT={pt}"))
print(json.dumps({"per_machine": len(jobs), "jobs": jobs}, indent=1))
