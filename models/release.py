#!/usr/bin/env python3
"""Move VEGA's trained networks out of git and into GitHub releases.

    python models/release.py manifest          # write models/MANIFEST.json (every runs/**/*.pt: size, sha256, release)
    python models/release.py upload [--go]     # upload each file to its release (dry run unless --go; needs gh)
    python models/release.py fetch RUN [RUN..] # download those runs' networks back into runs/<run>/ (checks sha256)
    python models/release.py fetch --canonical # the networks the app and eval/battery.json use
    python models/release.py fetch-jobs FILE   # everything the jobs in FILE (jobs.json format) start from or resume
    python models/release.py upload-run NAME   # (training workflow) a finished job's networks and checkpoint -> releases,
                                               # listed in runs/NAME/models.json, which is committed instead of the files

Two releases:
  models-canonical   the networks the app ships and the battery tests (eval/battery.json suites + what they need).
                     Replaced (new tag models-canonical-<date>) whenever the app moves to a newer network.
  models-archive     every other finished network, so any old job's INIT_PT can be restored with `fetch`.
  models-checkpoints the checkpoint of a job stopped at the time limit, so the next round resumes it.
Networks trained before main existed are listed in models/MANIFEST.json; each later run lists its own in
runs/<run>/models.json (one small file per run, so jobs finishing together never edit the same file).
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
STAGE = os.path.join(ROOT, "models", ".upload")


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
    """Create the releases if missing and upload every network not already there (safe to run again)."""
    man = json.load(open(MAN))
    for rel in sorted({e["release"] for e in man}):
        have = subprocess.run(["gh", "release", "view", rel, "--repo", REPO, "--json", "assets", "-q", ".assets[].name"],
                              capture_output=True, text=True)
        if have.returncode != 0:
            cmd = ["gh", "release", "create", rel, "--repo", REPO, "--target", os.environ.get("RELEASE_TARGET", "main"),
                   "--title", f"VEGA trained networks: {rel.split('-', 1)[1]}",
                   "--notes", "Trained VEGA networks. Listed with checksums in models/MANIFEST.json; "
                              "fetch with `python models/release.py fetch`. Assets are named <run>__<file>."]
            print(("" if go else "(dry run) ") + " ".join(cmd), flush=True)
            if go: subprocess.run(cmd, check=True)
            names = set()
        else:
            names = set(have.stdout.split())
        todo = [e for e in man if e["release"] == rel and e["asset"] not in names]
        print(f"{rel}: {len(names)} already there, {len(todo)} to upload", flush=True)
        for i in range(0, len(todo), 20):                                    # 20 files per gh call
            batch = []                                                       # gh names an asset after its file: link <run>__<file>
            for e in todo[i:i + 20]:
                ln = os.path.join(STAGE, e["asset"]); os.makedirs(STAGE, exist_ok=True)
                if not os.path.lexists(ln): os.symlink(os.path.join(ROOT, "runs", e["run"], e["file"]), ln)
                batch.append(ln)
            print(("" if go else "(dry run) ") + f"upload {i + len(batch)}/{len(todo)}", flush=True)
            if go: subprocess.run(["gh", "release", "upload", rel, *batch, "--repo", REPO], check=True)


def entries():
    man = json.load(open(MAN))
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "models.json"))):
        man += json.load(open(f))
    return man


def ensure_release(rel):
    """Create the release if it does not exist; return the names of the assets it holds."""
    have = subprocess.run(["gh", "release", "view", rel, "--repo", REPO, "--json", "assets", "-q", ".assets[].name"],
                          capture_output=True, text=True)
    if have.returncode == 0: return set(have.stdout.split())
    subprocess.run(["gh", "release", "create", rel, "--repo", REPO, "--target", os.environ.get("RELEASE_TARGET", "main"),
                    "--title", f"VEGA trained networks: {rel.split('-', 1)[1]}",
                    "--notes", "Trained VEGA networks, listed with checksums in models/MANIFEST.json and runs/*/models.json; "
                               "fetch with `python models/release.py fetch`. Assets are named <run>__<file>."], check=True)
    return set()


def upload_run(name):
    """Upload runs/<name>/*.pt to models-archive and *.ckpt to models-checkpoints; write runs/<name>/models.json."""
    d = os.path.join(ROOT, "runs", name); os.makedirs(STAGE, exist_ok=True); out = []
    for pat, rel in (("*.pt", "models-archive"), ("*.ckpt", "models-checkpoints")):
        have = ensure_release(rel)
        for old in [n for n in have if n.startswith(name + "__") and rel == "models-checkpoints"]:
            subprocess.run(["gh", "release", "delete-asset", rel, old, "--repo", REPO, "--yes"], check=True)   # a newer checkpoint, or none
        for p in sorted(glob.glob(os.path.join(d, pat))):
            f = os.path.basename(p); e = dict(run=name, file=f, bytes=os.path.getsize(p), sha256=sha(p), release=rel, asset=f"{name}__{f}")
            ln = os.path.join(STAGE, e["asset"])
            if not os.path.lexists(ln): os.symlink(p, ln)
            subprocess.run(["gh", "release", "upload", rel, ln, "--repo", REPO, "--clobber"], check=True); out.append(e)
    if out: json.dump(out, open(os.path.join(d, "models.json"), "w"), indent=1)
    elif os.path.exists(os.path.join(d, "models.json")): os.remove(os.path.join(d, "models.json"))
    print(name, ":", len(out), "files uploaded")


def fetch_jobs(path):
    """Fetch every run a jobs file refers to ($GITHUB_WORKSPACE/runs/<run>/...) and each job's own files (resume / test)."""
    d = json.load(open(path)); js = d if isinstance(d, list) else d["jobs"]
    runs = {j["name"] for j in js}
    for j in js:
        import re
        runs |= set(re.findall(r"runs/([A-Za-z0-9_.-]+)/", j.get("env", "")))
    fetch(sorted(runs))


def fetch(runs):
    man = entries(); can = canonical()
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
    {"manifest": lambda: manifest(), "upload": lambda: upload("--go" in rest), "fetch": lambda: fetch(rest),
     "fetch-jobs": lambda: fetch_jobs(rest[0]), "upload-run": lambda: upload_run(rest[0])}[cmd]()
