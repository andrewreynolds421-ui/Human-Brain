#!/usr/bin/env python3
"""Write a battery result (or the baseline) from run folders: one scoreboard per suite, merged.

    python eval/make_baseline.py --out eval/baseline.json                     # from runs/<suite model>/ (training-run tests)
    python eval/make_baseline.py --out out/battery.json --runs-dir runs --prefix eval_   # from runs/eval_<suite>/ (battery jobs)
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scoreboard import scoreboard  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--runs-dir", default=os.path.join(HERE, "..", "runs"))
ap.add_argument("--prefix", default="", help="battery jobs are runs/<prefix><suite>; empty = the suite's own training run")
a = ap.parse_args()
bat = json.load(open(os.path.join(HERE, "battery.json")))
m = {}
for suite, s in bat["suites"].items():
    d = os.path.join(a.runs_dir, a.prefix + suite if a.prefix else s["model"])
    try:
        m.update({f"{suite}/{k}": v for k, v in scoreboard(d).items()})
    except SystemExit as e:                                                # a suite that produced no result: its metrics show as missing
        print("no result:", e)
sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
json.dump(dict(commit=sha, made=datetime.date.today().isoformat(),
               models={k: s["model"] for k, s in bat["suites"].items()}, metrics=m), open(a.out, "w"), indent=1, sort_keys=True)
print(f"{len(m)} metrics -> {a.out}")
