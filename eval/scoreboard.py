#!/usr/bin/env python3
"""Turn one VEGA run's result files into a flat scoreboard: {metric_name: value}.

    python eval/scoreboard.py runs/b125_understanding            # prints the scoreboard as JSON
    python eval/scoreboard.py runs/b125_understanding --suite stories

A run folder holds the result JSON that hippo_events.py writes (events_*.json) and, with THINK_EVAL=1, a think_*.json.
Every metric is "higher is better" except names that end in "_error" (percent wrong). Metric names are stable so that
eval/compare.py can line up two scoreboards; a metric that a run does not report is simply absent.
"""
import argparse
import glob
import json
import os


def flat(prefix, d, out, keep=lambda k: True):
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and keep(k):
            out[f"{prefix}.{k}"] = float(v)


def scoreboard(run_dir):
    ev = [p for p in glob.glob(os.path.join(run_dir, "events_*.json")) if not p.endswith("_dopamine.json")]   # (Stage 137: the dopamine log is not a result)
    th = [p for p in glob.glob(os.path.join(run_dir, "think_*.json"))]
    if len(ev) != 1:
        raise SystemExit(f"{run_dir}: expected one events_*.json, found {len(ev)}")
    r = json.load(open(ev[0]))
    s = {}
    flat("task", r.get("tasks", {}), s)                                  # per task / per question kind, held-out test
    for k in ("mean_error", "val_mean_error"):
        if k in r: s[k] = float(r[k])
    if "passed_95" in r: s["passed_95"] = float(r["passed_95"])
    if "novel_mean_acc" in r: s["novel_mean_acc"] = float(r["novel_mean_acc"])   # made-up names never seen in training
    flat("world", r.get("world", {}), s)                                 # held-out names / objects / long stories
    flat("passages_both", r.get("passages_both", {}), s)                 # real-book passages, reader + memory
    for kind, v in (r.get("wiki") or {}).items():                        # Wikipedia fill-in-the-blank and SQuAD kinds
        if isinstance(v, dict):
            for m in ("acc", "source_right"):
                if m in v: s[f"wiki.{kind}.{m}"] = float(v[m])
    for kind, v in (r.get("speech") or {}).items():                      # the sentence it says, word for word
        if isinstance(v, dict) and "exact" in v: s[f"speech.{kind}.exact"] = float(v["exact"])
    if th:
        t = json.load(open(th[0]))
        for kind, v in t.items():                                        # thinking until sure (0.9 threshold)
            if isinstance(v, dict) and isinstance(v.get("sure0.9"), dict) and "acc" in v["sure0.9"]:
                s[f"think.{kind}.sure0.9"] = float(v["sure0.9"]["acc"])
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--suite", help="prefix every metric with this suite name")
    a = ap.parse_args()
    s = scoreboard(a.run_dir)
    if a.suite: s = {f"{a.suite}/{k}": v for k, v in s.items()}
    print(json.dumps(s, indent=1, sort_keys=True))
