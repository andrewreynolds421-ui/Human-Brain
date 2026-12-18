"""Run 6 table: per-depth test accuracy for each wiring and seed (answer from the hippocampus, CUE_DETACH+SEP_CLIP)."""
import json, glob, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else "results/s1_wired_run6"
pat = sys.argv[2] if len(sys.argv) > 2 else "detach_n16000"
rows = {}
for f in sorted(glob.glob(os.path.join(d, f"s1h_*_{pat}_s*.json"))):
    r = json.load(open(f)); rows.setdefault(r["condition"], {})[r["seed"]] = r
print("| Cortex | 1 link | 2 links | 3 links | mean overall |\n|---|---|---|---|---|")
for c in ("h01", "rewire_matched", "shuffle", "free"):
    if c not in rows: continue
    cells = [" / ".join(f"{100*rows[c][s]['accuracy_by_depth'][k]:.0f}" if s in rows[c] else "-" for s in range(4))
             for k in ("1 recalls", "2 recalls", "3 recalls")]
    m = sum(r["test_accuracy"] for r in rows[c].values()) / len(rows[c])
    print(f"| {c} | " + " | ".join(cells) + f" | {100*m:.0f} % |")
