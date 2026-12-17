#!/usr/bin/env python3
"""Side study S1: does the measured wiring help a network learn? (synth/wired_rnn.py has the network and the method)

Trains one network (one wiring condition, one seed, one task) by backpropagation through time and writes a JSON with
held-out accuracy, the learning curve, batches to 90 %, accuracy with 10 % of units silenced, and the mean activity of
each population.

Tasks
  recall  delayed recall: one of 8 patterns for 3 steps, a 10-40 step delay (100-400 ms), then report which one.
          Chance 12.5 %. (Replaced dms as the reported memory task: in the pilot even the unconstrained network
          stayed at chance on dms after 5,000 batches.)
  dms     delayed match-to-sample: one of 4 patterns, a 5-15 step delay (50-150 ms), a second pattern, then answer
          match / non-match. Chance 50 %.
  chain   the Stage 109 container stories (scripts/make_chain_task.py): "The ring is in the jar." one sentence per
          step, words as fixed random codes (no language model), then "where is the ring?" and six steps to answer
          with one of 7 places. 1-3 recalls per question (depth 0-2). Chance about 14 %.

  python scripts/wired_study.py --condition h01 --seed 0 --task recall --steps 4000
  python scripts/wired_study.py --all --seeds 0 1 2 3 --tasks recall chain --steps 4000 --jobs 4   # the experiment
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from synth.wired_rnn import CONDITIONS, Wiring, WiredRNN, column_data  # noqa: E402

# ---------------------------------------------------------------- tasks
DMS_N, DMS_T = 4, 24          # 4 patterns: a GRU pilot needed ~3,000 batches for 4, ~5,000 for 8


def dms_batch(rng, B):
    n_in = DMS_N + 1                                        # pattern channels + "answer now"
    u = np.zeros((DMS_T, B, n_in), np.float32)
    y = np.zeros(B, np.int64)
    for b in range(B):
        delay = rng.integers(5, 16)
        s = rng.integers(DMS_N)
        match = rng.random() < 0.5
        t2 = s if match else (s + rng.integers(1, DMS_N)) % DMS_N
        t0 = DMS_T - 6 - delay - 3                          # sample, delay, test (3), answer (3)
        u[t0:t0 + 3, b, s] = 1
        u[t0 + 3 + delay:t0 + 6 + delay, b, t2] = 1
        u[DMS_T - 3:, b, DMS_N] = 1
        y[b] = int(match)
    return torch.tensor(u), torch.tensor(y), None


REC_N, REC_T = 8, 48


def recall_batch(rng, B):
    """Delayed recall: one of 8 patterns for 3 steps, a 10-40 step delay (100-400 ms), then report which one."""
    u = np.zeros((REC_T, B, REC_N + 1), np.float32)
    y = rng.integers(REC_N, size=B)
    for b in range(B):
        delay = rng.integers(10, 41)
        t0 = REC_T - 3 - delay - 3
        u[t0:t0 + 3, b, y[b]] = 1
    u[REC_T - 3:, :, REC_N] = 1
    return torch.tensor(u), torch.tensor(y), None


def story_v2(m, rng, depth, n_chains=4, max_other=2):
    """Run 2 stories: n_chains chains, each ending in a DIFFERENT place, so guessing among the places in the story
    scores 1 / n_chains (run 1's stories often repeated places, and the networks learned that shortcut: their
    accuracy did not depend on the number of links)."""
    items = rng.choice(m.ITEM, n_chains, replace=False)
    places = rng.choice(m.PLACE, n_chains, replace=False)
    conts = list(rng.permutation(m.CONT))
    depths = [depth] + list(rng.integers(0, max_other + 1, n_chains - 1))
    sents, first = [], []
    for it, d, pl in zip(items, depths, places):
        path = [it] + [conts.pop() for _ in range(d)] + [pl]
        sents += [f"The {path[k]} is in the {path[k + 1]}." for k in range(len(path) - 1)]
    lines = [sents[o] for o in rng.permutation(len(sents))]
    return lines, f"Where is the {items[0]}?", str(places[0]), None


class Chain:
    THINK = 6

    def __init__(self, code_dim=24, seed=12345, version=1, think=None):
        import make_chain_task as m
        self.m = m
        words = m.CONT + m.ITEM + m.PLACE
        r = np.random.default_rng(seed)                     # word codes fixed across all networks
        self.code = {w: (r.standard_normal(code_dim) / np.sqrt(code_dim)).astype(np.float32) for w in words}
        self.places = list(m.PLACE)
        self.D = code_dim
        self.n_in = 2 * code_dim + 2                        # (thing, container) + question flag + answer-now flag
        self.n_out = len(self.places)
        self.version = version
        if think:
            self.THINK = think
        self.stage = 2                                       # max depth in use (curriculum sets it)

    def batch(self, rng, B, depths=None):
        depths = depths or tuple(range(self.stage + 1))
        stories = []
        for _ in range(B):
            d = int(rng.choice(depths))
            lines, q, a, _ = (story_v2(self.m, rng, d) if self.version == 2 else self.m.story(rng, d))
            stories.append((lines, q, a, d))
        T = max(len(s[0]) for s in stories) + 1 + self.THINK
        u = np.zeros((T, B, self.n_in), np.float32)
        y = np.zeros(B, np.int64)
        dep = np.zeros(B, np.int64)
        D = self.D
        for b, (lines, q, a, d) in enumerate(stories):
            off = T - (len(lines) + 1 + self.THINK)         # right-align so the answer always comes at the end
            for i, l in enumerate(lines):
                w = l.rstrip(".").split()
                u[off + i, b, :D] = self.code[w[1]]
                u[off + i, b, D:2 * D] = self.code[w[-1]]
            item = q.rstrip("?").split()[-1]
            u[off + len(lines), b, :D] = self.code[item]
            u[off + len(lines), b, 2 * D] = 1
            u[T - self.THINK:, b, 2 * D + 1] = 1
            y[b] = self.places.index(a)
            dep[b] = d
        return torch.tensor(u), torch.tensor(y), dep


def task_spec(name):
    if name == "dms":
        return dict(n_in=DMS_N + 1, n_out=2, batch=dms_batch, answer_steps=3)
    if name == "recall":
        return dict(n_in=REC_N + 1, n_out=REC_N, batch=recall_batch, answer_steps=3)
    if name == "chain2":
        c = Chain(version=2, think=12)
        return dict(n_in=c.n_in, n_out=c.n_out, batch=c.batch, answer_steps=1, chain=c, curriculum=True,
                    eval_batch=lambda rng, B: c.batch(rng, B, depths=(0, 1, 2)))
    c = Chain()
    return dict(n_in=c.n_in, n_out=c.n_out, batch=c.batch, answer_steps=1)


# ---------------------------------------------------------------- training
def loss_acc(net, spec, u, y, silence=None):
    out = net(u, silence=silence)[-spec["answer_steps"]:]   # (k, B, n_out)
    logits = out.mean(0)
    return F.cross_entropy(logits, y), (logits.argmax(1) == y).float(), logits


def run(condition, seed, task, steps, n_per_area=500, batch=64, lr=None, out_dir=".", data=None, eval_every=250,
        log=print, clip=1.0, best=False):
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("WS_THREADS", "1")))
    torch.set_flush_denormal(True)
    rng_w = np.random.default_rng(seed)
    t0 = time.time()
    wiring = Wiring(n_per_area=n_per_area, condition=condition, seed=seed, data=data)
    spec = task_spec(task)
    net = WiredRNN(wiring, spec["n_in"], spec["n_out"])
    lr = 1e-3 if condition == "free" else (lr or 3e-3)      # ASSUMED; --lr sets the wired conditions only
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    mask0 = net.weight().detach().clone()
    rng_train = np.random.default_rng(1_000 + seed)
    rng_val = np.random.default_rng(9_999)                  # the same check set for every network
    eval_batch = spec.get("eval_batch", spec["batch"])
    val = [eval_batch(rng_val, 256) for _ in range(2)]
    best_va, best_state, best_step = -1.0, None, None
    curve, to90 = [], None
    build_s = time.time() - t0
    t1 = time.time()
    for step in range(1, steps + 1):
        net.train()
        if spec.get("curriculum"):                          # 1 link for the first third, then up to 2, then up to 3
            spec["chain"].stage = min(2, 3 * (step - 1) // steps)
        u, y, _ = spec["batch"](rng_train, batch)
        loss, acc, _ = loss_acc(net, spec, u, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        opt.step()
        if step % eval_every == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                va = float(torch.cat([loss_acc(net, spec, vu, vy)[1] for vu, vy, _ in val]).mean())
            curve.append([step, round(va, 4)])
            if best and va > best_va:
                best_va, best_step = va, step
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            if to90 is None and va >= 0.9:
                to90 = step
            log(f"{condition} s{seed} {task} step {step} loss {loss.item():.3f} val {va:.3f} "
                f"({time.time() - t1:.0f} s)")
    train_s = time.time() - t1
    if best and best_state is not None:                     # score the best check-set point (chosen without test data)
        net.load_state_dict(best_state)

    # held-out test: fresh trials, a stream no network trained or was checked on
    net.eval()
    rng_test = np.random.default_rng(77_777)
    accs, deps, rates_sum, n_tr = [], [], None, 0
    silenced = []
    g = torch.Generator().manual_seed(4242)
    sil_masks = [(torch.rand(net.N, generator=g) >= 0.10).float() for _ in range(5)]
    with torch.no_grad():
        for _ in range(8):
            u, y, dep = eval_batch(rng_test, 256)
            _, a, _ = loss_acc(net, spec, u, y)
            accs.append(a)
            if dep is not None:
                deps.append(dep)
            silenced.append(torch.stack([loss_acc(net, spec, u, y, silence=s)[1].mean() for s in sil_masks]).mean())
            _, r = net(u, return_rates=True)
            rs = r.mean((0, 1))
            rates_sum = rs if rates_sum is None else rates_sum + rs
            n_tr += 1
    acc = torch.cat(accs)
    rates = (rates_sum / n_tr).numpy()
    pop_rate = {}
    for a_i, area in enumerate(("46d", "9/46d")):
        for k, p in enumerate(wiring.pops):
            sel = (wiring.area_of == a_i) & (wiring.pop_of == k)
            pop_rate[f"{area}:{p}"] = round(float(rates[sel].mean()), 4)
    by_depth = {}
    if deps:
        dep = np.concatenate(deps)
        for d in sorted(set(dep.tolist())):
            by_depth[str(d + 1) + " recalls"] = round(float(acc[torch.tensor(dep == d)].mean()), 4)

    # the wiring did not change: zero stays zero, signs stay signs
    W = net.weight().detach()
    off_mask_zero = bool((W[wiring.mask == 0] == 0).all()) if condition != "free" else None
    sign_kept = (bool(((torch.sign(W) * torch.sign(mask0))[torch.tensor(wiring.mask)] > 0).all())
                 if condition != "free" else None)
    res = dict(study="S1 wired network (side study)", condition=condition, seed=seed, task=task, steps=steps,
               batch=batch, lr=lr, clip=clip, scored_at=("best check-set point, step %s" % best_step) if best else "end", wiring=wiring.stats(), trained_numbers=net.n_trained(),
               trained_inside_network=net.n_trained_inside(),
               pathways_with_synapses=None if condition == "free" else int(
                   len(np.unique(wiring.label[wiring.mask]))),
               test_accuracy=round(float(acc.mean()), 4), test_trials=int(acc.numel()),
               accuracy_by_depth=by_depth, accuracy_10pct_silenced=round(float(torch.stack(silenced).mean()), 4),
               batches_to_90=to90, curve=curve, population_activity=pop_rate,
               mask_zero_kept=off_mask_zero, signs_kept=sign_kept,
               build_s=round(build_s, 1), train_s=round(train_s, 1), threads=torch.get_num_threads())
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"s1_{task}_{condition}_s{seed}.json")
    if os.environ.get("WS_SAVE_PT"):
        torch.save(net.state_dict(), path.replace(".json", ".pt"))
    json.dump(res, open(path, "w"), indent=1)
    log(f"wrote {path}: test {res['test_accuracy']:.3f}, silenced {res['accuracy_10pct_silenced']:.3f}, "
        f"to90 {to90}, {train_s:.0f} s")
    return res


def _one(args):
    cond, seed, task, steps, n, out, lr, clip, best = args
    return run(cond, seed, task, steps, n_per_area=n, out_dir=out, data=column_data(), lr=lr, clip=clip, best=best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="h01", choices=CONDITIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="recall", choices=("recall", "dms", "chain", "chain2"))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--n_per_area", type=int, default=500)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 free, 3e-3 wired")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--best", action="store_true", help="score the best check-set point, not the last step")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "s1_wired"))
    ap.add_argument("--all", action="store_true", help="every condition x --seeds x --tasks")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--tasks", nargs="*", default=["recall", "chain"])
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    if not a.all:
        run(a.condition, a.seed, a.task, a.steps, n_per_area=a.n_per_area, out_dir=a.out, lr=a.lr, clip=a.clip, best=a.best)
        return
    todo = [(c, s, t, a.steps, a.n_per_area, a.out, a.lr, a.clip, a.best) for t in a.tasks for s in a.seeds for c in a.conditions
            if not os.path.exists(os.path.join(a.out, f"s1_{t}_{c}_s{s}.json"))]     # resumable
    print(f"{len(todo)} networks to train")
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            for _ in pool.imap_unordered(_one, todo):
                pass
    else:
        for t in todo:
            _one(t)


if __name__ == "__main__":
    main()
