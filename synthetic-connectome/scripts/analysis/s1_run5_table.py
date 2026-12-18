"""Run 5 table: per-depth test accuracy for each wiring and seed (option B, answer from the hippocampus)."""
import json, glob, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else "results/s1_wired_run5"
rows = {}
for f in sorted(glob.glob(os.path.join(d, "s1h_*_B_s*.json"))):
    r = json.load(open(f))
    c = os.path.basename(f)[4:].rsplit("_B_s", 1)
    rows.setdefault(c[0], {})[int(c[1][:-5])] = r
for c in ("h01", "rewire_matched", "shuffle", "free"):
    if c not in rows: continue
    cells = []
    for k in ("1 recalls", "2 recalls", "3 recalls"):
        cells.append(" / ".join(f"{100*rows[c][s]['accuracy_by_depth'][k]:.0f}" if s in rows[c] else "-" for s in range(4)))
    print(f"| {c} | " + " | ".join(cells) + " |")
