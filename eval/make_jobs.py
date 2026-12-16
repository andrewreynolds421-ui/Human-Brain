#!/usr/bin/env python3
"""Prepare the battery as VEGA jobs: put each suite's trained network in runs/eval_<suite>/ and print a jobs list.

runs/run_pack.py tests a network instead of training it when runs/<name>/ already holds the .pt that the job's flags
would write (hippo_events.py skips training when the model file exists), so a battery job is the suite's original
training job, renamed, with the finished network already in place.

    python eval/make_jobs.py --models DIR > runs/jobs.json      # DIR holds <model>/<file> for every suite (from the release)
"""
import argparse
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); a = ap.parse_args()
bat = json.load(open(os.path.join(HERE, "battery.json")))
jobs = []
for suite, s in bat["suites"].items():
    d = os.path.join(ROOT, "runs", "eval_" + suite); os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(a.models, s["model"], s["file"]), d)
    for n in s.get("needs", []):                                           # e.g. the grown vocabulary the reader uses
        src, dst = os.path.join(a.models, n), os.path.join(ROOT, "runs", n)
        if os.path.abspath(src) != os.path.abspath(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst)
    jobs.append(dict(name="eval_" + suite, script=s["script"], flags=s["flags"], seed=s["seed"],
                     questions=s["questions"], env=s["env"], threads=4))
print(json.dumps({"per_machine": 1, "jobs": jobs}, indent=1))
