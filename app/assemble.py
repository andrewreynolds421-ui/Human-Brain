"""Gather what the VEGA app carries into one folder: the networks, the reader, the answer lists and the code that runs them.

    python app/assemble.py --reader PATH/awake_s0.pt --out vega

Run from the repository root (branch vega-runs). Which network each tab uses is vega_chat.NETS[...]["run"]: the newest
finished run of that name in runs/<run>/. Nothing licensed is copied: networks, word lists and answer lists only.
"""
import argparse, glob, json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "synthetic-connectome", "scripts")
CODE = ["vega_chat.py", "hippo_events.py", "grow_vocab.py", "phenomena.py", "picture_pages.py", "picture_check.py", "grammar_memory.py",
        "grammar.py", "output_order.py", "sleep_grammar.py", "frames.py", "childes.py", "register.py", "spelling.py", "world.py",
        "hippocampus.py", "hippo_babi.py", "night.py"]          # what a worker imports (checked with an audit hook, Stage 128b)

EARS_CODE = ["hear.py", "ears.py", "ears_spell.py", "ears_reader.py"]   # Stage 143: VEGA's ears (and the cochlea, below)
ap = argparse.ArgumentParser(); ap.add_argument("--reader", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ears", help="ears_vega_s0.pt (hear.py bundle); optional"); ap.add_argument("--hear-sample", help="a short recording + .txt for the check")
ap.add_argument("--eyes", help="eyes_vega_s0.pt (see.py bundle); optional")
a = ap.parse_args()
sys.path.insert(0, SCRIPTS); import vega_chat as VC
out = os.path.abspath(a.out); shutil.rmtree(out, ignore_errors=True); os.makedirs(os.path.join(out, "code"))
for f in CODE: shutil.copy(os.path.join(SCRIPTS, f), os.path.join(out, "code", f))
shutil.copy(a.reader, os.path.join(out, "reader_s0.pt"))
shutil.copy(os.path.join(ROOT, "synthetic-connectome", "data", "reader_vocab_s0.txt"), out)
shutil.copy(os.path.join(ROOT, "runs", "v119_grow_vocab_s0", "grown_vocab_s0.pt"), out)
if any("LONG_READER" in v["env"] for v in VC.NETS.values()):                  # Stage 134: the reader taught on whole passages
    shutil.copy(os.path.join(ROOT, "runs", "r134_long_reader", "long_reader_s0.pt"), out)
nets = {}
for k, v in VC.NETS.items():
    pts = [p for p in glob.glob(os.path.join(ROOT, "runs", v["run"], "*.pt")) if not os.path.basename(p).startswith("think_") and not p.endswith("_reader.pt")]
    if len(pts) != 1: raise SystemExit(f"{k}: expected one network in runs/{v['run']}, found {pts}")
    shutil.copy(pts[0], os.path.join(out, k + ".pt")); shutil.copy(os.path.join(ROOT, "app", f"answers_{k}.json"), out)
    nets[k] = dict(v, file=k + ".pt", answers=f"answers_{k}.json")
    if v.get("reader"):                                                       # Stage 132: the reader as its nights left it
        rd = glob.glob(os.path.join(ROOT, "runs", v["run"], "*_reader.pt"))
        if len(rd) != 1: raise SystemExit(f"{k}: expected one night-made reader in runs/{v['run']}, found {rd}")
        shutil.copy(rd[0], os.path.join(out, k + "_reader.pt")); nets[k]["reader_file"] = k + "_reader.pt"
json.dump(nets, open(os.path.join(out, "nets.json"), "w"), indent=1)
if a.ears:
    for f in EARS_CODE: shutil.copy(os.path.join(SCRIPTS, f), os.path.join(out, "code", f))
    shutil.copy(os.path.join(ROOT, "synthetic-connectome", "synth", "cochlea.py"), os.path.join(out, "code", "cochlea.py"))
    shutil.copy(a.ears, os.path.join(out, "ears_vega_s0.pt"))
    if a.hear_sample:
        shutil.copy(a.hear_sample, os.path.join(out, "hear_check.wav"))
        if os.path.exists(a.hear_sample[:-4] + ".txt"): shutil.copy(a.hear_sample[:-4] + ".txt", os.path.join(out, "hear_check.txt"))
    print("ears included")
if a.eyes:                                                                    # Stage 144: VEGA's eyes
    for f in ["see.py", "eyes_coco.py", "ears.py", "ears_reader.py"]: shutil.copy(os.path.join(SCRIPTS, f), os.path.join(out, "code", f))
    shutil.copy(a.eyes, os.path.join(out, "eyes_vega_s0.pt")); print("eyes included")
print({k: v["run"] for k, v in nets.items()}, "->", out)
