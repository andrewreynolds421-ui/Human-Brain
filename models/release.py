#!/usr/bin/env python3
"""Move VEGA's trained networks out of git and into GitHub releases.

    python models/release.py manifest          # write models/MANIFEST.json (every runs/**/*.pt: size, sha256, release)
    python models/release.py upload [--go]     # upload each file to its release (dry run unless --go; needs gh)
    python models/release.py fetch RUN [RUN..] # download those runs' networks back into runs/<run>/ (checks sha256)
    python models/release.py fetch --canonical # the networks the app and eval/battery.json use

Two releases:
  models-canonical   the networks the app ships and the battery tests (eval/battery.json suites + what they need).
                     Replaced (new tag models-canonical-<date>) whenever the app moves to a newer network.
  models-archive     every other finished network, so any old job's INIT_PT can be restored with `fetch`.
Asset names are <run>__<file> because one release cannot hold two files with the same name.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAN = os.path.join(ROOT, "models", "MANIFEST.json")
REPO = "andrewreynolds421-ui/Human-Brain"


def canonical():
    bat = json.load(open(os.path.join(ROOT, "eval", "battery.json")))
    c = {f"{s['model']}/{s['file']}" for s in bat["suites"].values()}
    c |= {n for s in bat["suites"].values() for n in s.get("needs", [])}
    return c


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def manifest():
    can = canonical(); out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "*.pt"))):
        rel = os.path.relpath(p, os.path.join(ROOT, "runs")); run, f = rel.split(os.sep)
        out.append(dict(run=run, file=f, bytes=os.path.getsize(p), sha256=sha(p),
                        release="models-canonical" if rel in can else "models-archive", asset=f"{run}__{f}"))
    json.dump(out, open(MAN, "w"), indent=1)
    print(f"{len(out)} networks, {sum(e['bytes'] for e in out) / 1e9:.2f} GB -> {MAN}")


def upload(go):
    for e in json.load(open(MAN)):
        src = os.path.join(ROOT, "runs", e["run"], e["file"]); cmd = ["gh", "release", "upload", e["release"], f"{src}#{e['asset']}", "--repo", REPO, "--clobber"]
        print(("" if go else "(dry run) ") + " ".join(cmd))
        if go: subprocess.run(cmd, check=True)


def fetch(runs):
    man = json.load(open(MAN)); can = canonical()
    want = [e for e in man if (f"{e['run']}/{e['file']}" in can if runs == ["--canonical"] else e["run"] in runs)]
    for e in want:
        dst = os.path.join(ROOT, "runs", e["run"], e["file"]); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and sha(dst) == e["sha256"]: continue
        url = f"https://github.com/{REPO}/releases/download/{e['release']}/{e['asset']}"
        print("fetch", url, flush=True); urllib.request.urlretrieve(url, dst)
        if sha(dst) != e["sha256"]: raise SystemExit(f"checksum mismatch: {dst}")
    print(f"{len(want)} networks in runs/")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"manifest": lambda: manifest(), "upload": lambda: upload("--go" in rest), "fetch": lambda: fetch(rest)}[cmd]()
