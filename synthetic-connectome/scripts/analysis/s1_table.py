"""Generic S1 table: per-depth test accuracy per wiring and seed, for result files s1h_<cond>_<tag>_s<seed>.json.
Usage: python s1_table.py <results dir> <tag>   e.g. results/s1_wired_run7 conj_n8000"""
import json, glob, os, sys
d, tag = sys.argv[1], sys.argv[2]
rows = {}
for f in sorted(glob.glob(os.path.join(d, f"s1h_*_{tag}_s*.json"))):
    r = json.load(open(f)); rows.setdefault(r["condition"], {})[r["seed"]] = r
print("| Cortex | 1 link | 2 links | 3 links | mean overall |\n|---|---|---|---|---|")
for c in ("h01", "rewire_matched", "shuffle", "free"):
    if c not in rows: continue
    cells = [" / ".join(f"{100*rows[c][s]['accuracy_by_depth'][k]:.0f}" if s in rows[c] else "-" for s in range(4))
             for k in ("1 recalls", "2 recalls", "3 recalls")]
    m = sum(r["test_accuracy"] for r in rows[c].values()) / len(rows[c])
    print(f"| {c} | " + " | ".join(cells) + f" | {100*m:.0f} % |")
