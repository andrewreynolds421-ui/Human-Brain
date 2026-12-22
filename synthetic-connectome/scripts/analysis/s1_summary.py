#!/usr/bin/env python3
"""Side study S1: summarise results/s1_wired/*.json into a table per task and condition (mean, spread, solved)."""
import glob
import json
import os
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "results", "s1_wired")
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(D, "s1_*.json")))]
out = {}
for task in sorted({r["task"] for r in rows}):
    for cond in ("h01", "rewire", "rewire_matched", "shuffle", "free"):
        rs = [r for r in rows if r["task"] == task and r["condition"] == cond]
        if not rs:
            continue
        acc = np.array([r["test_accuracy"] for r in rs])
        sil = np.array([r["accuracy_10pct_silenced"] for r in rs])
        to90 = [r["batches_to_90"] for r in rs]
        depth = {}
        for r in rs:
            for k, v in r.get("accuracy_by_depth", {}).items():
                depth.setdefault(k, []).append(v)
        s = dict(n=len(rs), seeds=[r["seed"] for r in rs], acc_mean=round(float(acc.mean()), 3),
                 acc_min=round(float(acc.min()), 3), acc_max=round(float(acc.max()), 3),
                 acc_each=acc.round(3).tolist(), silenced_mean=round(float(sil.mean()), 3),
                 reached_90=sum(t is not None for t in to90), batches_to_90=to90,
                 by_depth={k: round(float(np.mean(v)), 3) for k, v in sorted(depth.items())},
                 synapses=int(np.mean([r["wiring"]["synapses"] for r in rs])),
                 pathways_with_synapses=rs[0]["pathways_with_synapses"],
                 trained_inside_network=rs[0]["trained_inside_network"])
        out[f"{task}/{cond}"] = s
        print(f"{task:7s} {cond:8s} acc {s['acc_mean']:.3f} [{s['acc_min']:.3f}-{s['acc_max']:.3f}] "
              f"each {s['acc_each']} 90%: {s['reached_90']}/{s['n']} {to90} silenced {s['silenced_mean']:.3f} "
              f"{s['by_depth']}")
json.dump(out, open(os.path.join(D, "summary.json"), "w"), indent=1)
