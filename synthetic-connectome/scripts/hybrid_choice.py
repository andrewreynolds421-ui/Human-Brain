"""Stage 122: the first hybrid VEGA - the spiking cortex decides, the fast networks know.

The fast networks (reader, hippocampal memory, prefrontal loop: the conversation network of Stage 118) read each
question and propose an answer. What they know about it - how sure the answer is (top probability, margin to the
runner-up, spread) and the know head - is turned into a pattern of activity on the spiking cortex's cue cells
(a place code per signal). The spiking cortex (H01 columns, basal-ganglia loop, dopamine critic; Stages 1-49)
chooses: ANSWER now, or CHECK first (look it up / ask). Reward, as the basal ganglia and dopamine learn it:
answer right +1, answer wrong -1, check +CHECK_REWARD (safe but slow). The best policy answers only when the
fast networks are likely right, so the cortex has to learn to read their confidence from reward alone.

  python scripts/hybrid_choice.py --dump hybrid_dump.npz --train 300 --test 200 --n_scale 0.015 --areas two
Writes hybrid_<tag>.json (and a partial every 20 trials) to EV_OUT.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np


def code(x, n):
    """the four signals as place codes on n cue cells: a bump per signal at its value (0..1)"""
    m = n // len(x); out = np.zeros(n)
    for j, v in enumerate(np.clip(x, 0, 1)):
        c = v * (m - 1); idx = np.arange(m)
        out[j * m:(j + 1) * m] = np.exp(-0.5 * ((idx - c) / max(1.0, m / 10)) ** 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True); ap.add_argument("--train", type=int, default=300); ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--n_scale", type=float, default=0.015); ap.add_argument("--areas", default="two", choices=["two", "all"])
    ap.add_argument("--check_reward", type=float, default=0.3); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--tag", default=""); ap.add_argument("--signals", default="0,1,2,3")
    a = ap.parse_args()
    out = os.environ.get("EV_OUT", "."); os.makedirs(out, exist_ok=True)
    D = np.load(a.dump); rng = np.random.default_rng(a.seed); sig = [int(x) for x in a.signals.split(",")]
    Xtr, Rtr = D["train_x"], D["train_right"].astype(bool); Xte, Rte, Kte = D["test_x"], D["test_right"].astype(bool), D["test_kind"]
    reward = lambda act, right: (1.0 if right else -1.0) if act == 0 else a.check_reward
    # baselines on the same test items
    pr = np.clip(Xtr[:, 0], 0, 1); best = max(((float(np.mean([reward(0 if p >= th else 1, r) for p, r in zip(pr, Rtr)])), th) for th in np.linspace(0, 1, 41)))
    th = best[1]; te = np.arange(len(Xte)) if len(Xte) <= a.test else rng.choice(len(Xte), a.test, replace=False)
    base = dict(always_answer=float(np.mean([reward(0, Rte[i]) for i in te])), always_check=a.check_reward,
                threshold_on_confidence=float(np.mean([reward(0 if Xte[i, 0] >= th else 1, Rte[i]) for i in te])), threshold=float(th),
                know_head=float(np.mean([reward(0 if Xte[i, 3] >= 0.5 else 1, Rte[i]) for i in te])),
                perfect=float(np.mean([reward(0 if Rte[i] else 1, Rte[i]) for i in te])), fast_networks_right=float(Rte[te].mean()))
    repo = os.environ.get("REPO_SC")
    if repo: os.chdir(repo); sys.path.insert(0, repo)
    try:
        import brian2  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "brian2", "scipy", "matplotlib"], check=True)
    from synth.learner import build_learner_network, LearnerColumn, QUICK_SETTINGS, WTA_REF_POOL
    col = build_learner_network(n_scale=a.n_scale, seed=a.seed, preset="human_h01_dendritic_v2", areas="all" if a.areas == "all" else None)
    L = LearnerColumn(col, genome=dict(eta=QUICK_SETTINGS["eta"], wta_ref_pool=WTA_REF_POOL), seed=a.seed, structural=True,
                      surprise_gain=3.0, uncert_gain=2.0, fast=True, lean=True, selection="bg", da_kw={}, n_actions=2, pattern_cues=True)
    n = int(L.cue_cells_all.size); path = os.path.join(out, f"hybrid_{a.areas}_{a.n_scale:g}{a.tag}.json")
    st = dict(stage="122 hybrid: spiking cortex chooses, fast networks know", areas=a.areas, n_scale=a.n_scale, cue_cells=n,
              check_reward=a.check_reward, signals=sig, baselines=base, train=[], test=None)
    t0 = time.time(); tr = rng.choice(len(Xtr), a.train, replace=len(Xtr) < a.train)
    for k, i in enumerate(tr):                                                     # learning: reward after every choice
        r = L.trial(code(Xtr[i, sig], n)); act = int(r.get("choice", 2)) - 1; rw = reward(act, Rtr[i]); L.reward(rw)
        st["train"].append([int(act), round(rw, 2), bool(Rtr[i]), round(float(Xtr[i, 0]), 3)])
        if (k + 1) % 20 == 0:
            last = st["train"][-50:]
            st.update(trials_done=k + 1, minutes=round((time.time() - t0) / 60, 1), recent_reward=round(float(np.mean([x[1] for x in last])), 3),
                      recent_answer_share=round(float(np.mean([x[0] == 0 for x in last])), 3)); json.dump(st, open(path, "w")); print(k + 1, st["recent_reward"], st["recent_answer_share"], flush=True)
    res = []                                                                        # test: no reward, new questions
    for i in te:
        r = L.trial(code(Xte[i, sig], n)); act = int(r.get("choice", 2)) - 1; res.append([act, reward(act, Rte[i]), bool(Rte[i]), int(Kte[i])])
    res = np.array(res, float)
    ans = res[:, 0] == 0
    st["test"] = dict(items=len(res), mean_reward=float(res[:, 1].mean()), answer_share=float(ans.mean()),
                      right_when_answered=float(res[ans, 2].mean()) if ans.any() else None, right_when_checked=float(res[~ans, 2].mean()) if (~ans).any() else None,
                      by_kind={str(int(k)): dict(n=int((res[:, 3] == k).sum()), answer_share=float(ans[res[:, 3] == k].mean()), reward=float(res[res[:, 3] == k, 1].mean())) for k in np.unique(res[:, 3])})
    st.update(minutes=round((time.time() - t0) / 60, 1), done=True); json.dump(st, open(path, "w"), indent=1); print(json.dumps(st["test"]), json.dumps(base), flush=True)


if __name__ == "__main__":
    main()
