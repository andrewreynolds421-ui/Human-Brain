#!/usr/bin/env python3
"""Compare a battery result with the baseline; exit 1 if anything got worse by more than the tolerance.

    python eval/compare.py eval/baseline.json out/battery.json [--md report.md]

Tolerances (eval/battery.json "tolerance") are in points: an accuracy falling by more than `acc_points` / 100, or a
"_error" metric rising by more than `error_points`, is a regression. A metric in the baseline that is missing from the
result is also a regression (a test silently stopped running). New metrics are listed but never fail the check.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline"); ap.add_argument("result"); ap.add_argument("--md")
    a = ap.parse_args()
    base = json.load(open(a.baseline))["metrics"]; res = json.load(open(a.result))["metrics"]
    tol = json.load(open(os.path.join(HERE, "battery.json")))["tolerance"]
    worse, better, missing = [], [], []
    for k, b in sorted(base.items()):
        if k not in res: missing.append(k); continue
        r = res[k]
        if k.endswith("_error"):
            d = r - b; bad = d > tol["error_points"]; good = d < -tol["error_points"]
        elif k.endswith("passed_95"):
            d = r - b; bad = d < 0; good = d > 0
        else:
            d = (r - b) * 100; bad = d < -tol["acc_points"]; good = d > tol["acc_points"]
        (worse if bad else better if good else []).append((k, b, r, d))
    new = sorted(set(res) - set(base))
    lines = [f"# VEGA battery: {len(worse)} worse, {len(better)} better, {len(missing)} missing, "
             f"{len(base) - len(worse) - len(better) - len(missing)} unchanged, {len(new)} new", ""]
    for title, rows in (("Worse", worse), ("Better", better)):
        if rows:
            lines += [f"## {title}", "", "| metric | baseline | now | change (points) |", "|---|---|---|---|"]
            lines += [f"| {k} | {b:.4g} | {r:.4g} | {d:+.1f} |" for k, b, r, d in rows] + [""]
    if missing: lines += ["## Missing (test did not run)", ""] + [f"- {k}" for k in missing] + [""]
    if new: lines += ["## New metrics (not in baseline)", ""] + [f"- {k}" for k in new] + [""]
    text = "\n".join(lines); print(text)
    if a.md: open(a.md, "w").write(text)
    sys.exit(1 if worse or missing else 0)


if __name__ == "__main__":
    main()
