"""Stage 121: how small can a full brain be? Measures what each part of VEGA costs at a given size.

Part "cortex": the spiking model of Stages 1-49 (H01 columns, eight association areas joined by macaque long-range
wiring, the basal-ganglia loop and the dopamine critic) built at --n_scale (share of the real neuron count),
then a few cue trials with reward. Records neurons, synapses, peak memory, build time and time per trial.
Part "language": parameter counts and memory of the reading and memory networks (Stages 50-120) at their
current size and at wider sizes, computed from the saved networks.

  python scripts/size_full_brain.py --part cortex --n_scale 0.015 --trials 4
  python scripts/size_full_brain.py --part language
Writes size_<part>_<scale>.json to EV_OUT (default .). On GitHub the repo's synthetic-connectome folder is used
(REPO_SC) because the spiking model reads its wiring tables from results/.
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6          # Linux: kilobytes


def watch(path, state):
    """write the progress every 30 s, so a run killed for memory still leaves its numbers"""
    while not state.get("done"):
        state["peak_gb_so_far"] = round(peak_gb(), 3)
        json.dump(state, open(path, "w"), indent=1)
        time.sleep(30)


def cortex(a, out):
    repo = os.environ.get("REPO_SC")
    if repo: os.chdir(repo); sys.path.insert(0, repo)
    try:
        import brian2  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "brian2", "scipy", "matplotlib"], check=True)
    import numpy as np
    from synth.learner import build_learner_network, LearnerColumn, QUICK_SETTINGS, WTA_REF_POOL
    path = os.path.join(out, f"size_cortex_{a.n_scale:g}_{a.areas}.json")
    st = dict(stage="121 size: cortex", n_scale=a.n_scale, areas=a.areas, selection=a.selection, dopamine=a.dopamine)
    threading.Thread(target=watch, args=(path, st), daemon=True).start()
    t0 = time.time()
    col = build_learner_network(n_scale=a.n_scale, seed=a.seed, preset="human_h01_dendritic_v2",
                                areas="all" if a.areas == "all" else None)
    st["build_s"] = round(time.time() - t0, 1); st["peak_gb_after_build"] = round(peak_gb(), 3)
    L = LearnerColumn(col, genome=dict(eta=QUICK_SETTINGS["eta"], wta_ref_pool=WTA_REF_POOL), seed=a.seed,
                      structural=True, surprise_gain=3.0, uncert_gain=2.0, fast=True, lean=True,
                      selection=a.selection, da_kw={} if a.dopamine else None)
    st["setup_s"] = round(time.time() - t0, 1)
    try:                                                                       # size of what was built
        from brian2 import NeuronGroup, Synapses
        objs = [o for o in getattr(L, "net", None).objects] if getattr(L, "net", None) is not None else []
        st["neurons"] = int(sum(len(o) for o in objs if isinstance(o, NeuronGroup)))
        st["synapses"] = int(sum(len(o) for o in objs if isinstance(o, Synapses)))
    except Exception as e:
        st["size_note"] = f"could not count: {e!r}"[:200]
    times, right = [], 0
    for i in range(a.trials):
        cue = "A" if i % 2 == 0 else "B"; t1 = time.time()
        r = L.trial(cue); good = (r.get("choice") == (0 if cue == "A" else 1)); right += good
        L.reward(1.0 if good else -1.0); times.append(time.time() - t1)
        st["trial_s"] = [round(x, 2) for x in times]; st["peak_gb_so_far"] = round(peak_gb(), 3)
    st.update(peak_gb=round(peak_gb(), 3), mean_trial_s=round(float(np.mean(times)), 2) if times else None, done=True)
    json.dump(st, open(path, "w"), indent=1); print(json.dumps(st), flush=True)


def language(a, out):
    import glob
    import torch
    root = os.environ.get("RUNS", "runs")
    st = dict(stage="121 size: language")
    for name, pat in [("memory (bAbI network 0)", "s110_babi_s0/*.pt"), ("memory (conversation network)", "d118_dialog_day_960k/*.pt"),
                      ("unified network 0", "u118_unified_s0/*.pt"), ("grown reader", "v119_grow_vocab_s0/*.pt")]:
        f = sorted(glob.glob(os.path.join(root, pat)))
        if not f: continue
        sd = torch.load(f[0], map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
        n = sum(v.numel() for v in sd.values() if hasattr(v, "numel")) if isinstance(sd, dict) else None
        st[name] = dict(parameters=n, mb_fp32=round(4 * n / 1e6, 1) if n else None, mb_fp16=round(2 * n / 1e6, 1) if n else None)
    # the reader (Stage 73 reading network): word table 21,869 x 128, ending tables 2,286 x 128, GRU 192 -> 256, output layer
    def reader(words, emb, hid):
        return words * emb + 2286 * emb + 3 * (emb + 64 + hid + 2) * hid + int(1.55e6 * hid / 256)
    st["reader_estimates"] = {f"{w} words, {h} wide": reader(w, 128, h) for w in (21869, 26869, 41869) for h in (256, 512, 1024)}
    path = os.path.join(out, "size_language.json"); json.dump(st, open(path, "w"), indent=1); print(json.dumps(st), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="cortex", choices=["cortex", "language"]); ap.add_argument("--n_scale", type=float, default=0.015)
    ap.add_argument("--areas", default="all", choices=["all", "two"]); ap.add_argument("--selection", default="bg", choices=["bg", "wta"])
    ap.add_argument("--dopamine", type=int, default=1); ap.add_argument("--trials", type=int, default=4); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = os.environ.get("EV_OUT", "."); os.makedirs(out, exist_ok=True)
    (cortex if a.part == "cortex" else language)(a, out)


if __name__ == "__main__":
    main()
