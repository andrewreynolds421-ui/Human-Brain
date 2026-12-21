#!/usr/bin/env python3
"""Side study S1, run 3: the wired cortex (synth/wired_rnn.py) with VEGA's data-wired hippocampus
(scripts/hippo_wired.py, Stage 81) attached, on the shortcut-free container chains (task chain2).

Run 2 showed that no wired network could chain on its own: they guess among the story's four places (25 %).
Here the cortex can store each sentence in the hippocampus and recall from it while it thinks:

  reading   each sentence is shown for 2 steps; on the 2nd the cortex writes one event:
            key  = K * r_ctx  -> entorhinal layer II (the "what" cue)
            value= Vv * r_ctx -> entorhinal layer III (the content)
  thinking  12 steps; on each, the cortex sends a cue (C * r_ctx), the hippocampus completes it in CA3 and returns
            the stored content through CA1 -> subiculum; that content enters the cortex on the next step
  answer    read out from 9/46d L5E on the last step, as before

r_ctx = the excitatory L2/3 and L5 units of both areas (ASSUMED: the cortex -> entorhinal projection; the return
path enters 46d L4E with the task input, ASSUMED). The hippocampus is unchanged code from Stage 81: subfield sizes
from human counts, mossy fibres fixed and sparse, recurrent collaterals and Schaffer synapses written by a delta
rule during the story; its entorhinal maps and gains train with the cortex.

Every wiring condition gets the same hippocampus; only the cortex wiring changes.

  python scripts/wired_hippo.py --condition h01 --seed 100 --steps 8000
  python scripts/wired_hippo.py --all --seeds 0 1 2 3 --steps 8000 --jobs 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from synth.wired_rnn import CONDITIONS, PER_WEIGHT, Wiring, WiredRNN, column_data  # noqa: E402
from synth.microns_wiring import CONDITIONS as MICRONS_CONDITIONS  # noqa: E402
import wired_study as ws  # noqa: E402
import hippo_wired as hw  # noqa: E402

E = 48                    # width of the entorhinal key / value / cue vectors (ASSUMED)
READ_STEPS = 2            # steps per sentence (ASSUMED)
THINK = 12
HIPPO_LR = 1e-3           # Stage 81 trained the hippocampus at 1e-3; at the cortex's 3e-3 it learned 1-link recall
                          # only to ~84 % and unstably in a stand-alone check (17 Dec)


class CortexHippo(nn.Module):
    def __init__(self, wiring, code_dim, n_out, seed, hippo=True, store_from="cortex", cue_from="cortex",
                 answer_from="cortex"):
        super().__init__()
        self.cue_from, self.answer_from = cue_from, answer_from     # diagnostics: input / recall short-cuts
        self.store_from = store_from                            # cortex | input (diagnostic: sentence -> entorhinal directly)
        self.D = code_dim
        self.hippo = hippo
        n_in = 2 * code_dim + 2 + E                            # (thing, container), question, answer-now, recalled
        self.ctx = WiredRNN(wiring, n_in, n_out)
        k = {p: i for i, p in enumerate(wiring.pops)}
        sel = np.isin(wiring.pop_of, [k["L23E"], k["L5E"]])
        if os.environ.get("EC_ALL"):                            # run 4 option: every excitatory unit -> entorhinal
            sel = np.isin(wiring.pop_of, [k["L23E"], k["L4E"], k["L5E"], k["L6E"]])
        self.register_buffer("ec_units", torch.tensor(np.nonzero(sel)[0]))
        # run 4 (cortex fixes): recalled content also enters 9/46d L2/3E (ASSUMED: hippocampal output reaches many
        # association areas through entorhinal deep layers); and the answer may come at any thinking step
        b_units = np.nonzero((wiring.area_of == (0 if hasattr(wiring, "in_idx") else 1)) & (wiring.pop_of == k["L23E"]))[0]
        self.register_buffer("ret_units", torch.tensor(b_units))
        self.ret = nn.Linear(E, len(b_units), bias=False)
        self.return_both, self.answer_any = False, False
        n = int(sel.sum())
        self.key, self.val, self.cue = nn.Linear(n, E), nn.Linear(n, E), nn.Linear(n, E)
        self.key_in, self.val_in = nn.Linear(code_dim, E), nn.Linear(code_dim, E)
        self.words = nn.Linear(code_dim, E)                   # store_from "words": ONE code for every word
        self.cue_in, self.cue_rec, self.ans_rec = nn.Linear(code_dim, E), nn.Linear(E, E), nn.Linear(E, n_out)
        self.core = hw.build_core(torch, E, seed, mode="wired")
        self.gru = None
        self.n_out = n_out
        self.V_stage = nn.Linear(len(self.ctx.out_units), n_out + 1)  # run 5: the places + "not yet"
        if os.environ.get("CTX_GRU"):                       # control: a standard GRU (as VEGA's reader) as the cortex
            H = int(os.environ["CTX_GRU"])
            self.gru = nn.GRUCell(n_in + E, H)
            self.register_buffer("ec_units", torch.arange(H))
            self.key, self.val, self.cue = nn.Linear(H, E), nn.Linear(H, E), nn.Linear(H, E)
            self.ret, self.V_g = nn.Identity(), nn.Linear(H, n_out)
            self.V_stage = nn.Linear(H, n_out + 1)

    def read_stage(self, r):
        return self.V_stage(r) if self.gru is not None else self.V_stage(r[:, self.ctx.out_units])

    def read(self, r):
        return self.V_g(r) if self.gru is not None else self.ctx.V(r[:, self.ctx.out_units])

    def forward(self, story_in, n_sent, q_in, silence=None):
        """story_in (S, B, n_in0) one row per sentence (right-aligned, zero rows before a story starts), n_sent (B,),
        q_in (B, n_in0). Returns logits (B, n_out)."""
        c = self.ctx
        S, B, n0 = story_in.shape
        q_item = q_in[:, n0:] if q_in.shape[1] > n0 else q_in[:, :self.D]   # run 7: the asked item's own code
        q_in = q_in[:, :n0]                                                  # (target only; never seen by the cortex)
        W = c.weight()
        alpha = torch.sigmoid(c.alpha_logit)[c.group]
        b = c.bias[c.group]
        x = torch.zeros(B, c.N if self.gru is None else self.gru.hidden_size)
        rec = torch.zeros(B, E)
        mem = self.core.new_memory(B) if self.hippo else None

        if os.environ.get("RATE_FN") == "bounded":              # rates saturate (0..1), like a maximum firing rate
            act = lambda v: torch.tanh(F.softplus(v))
        else:
            act = F.softplus

        def step(x, u, extra=None):
            if self.gru is not None:
                h = self.gru(torch.cat([u, extra if extra is not None else torch.zeros(B, E)], 1), x)
                return h, h
            r = act(x)
            if silence is not None:
                r = r * silence
            inp = torch.zeros(B, c.N).index_add(1, c.in_units, c.U(u))
            if extra is not None:
                inp = inp.index_add(1, self.ret_units, extra)
            drive = r @ W.T + b + inp
            if self.training and c.noise:
                drive = drive + c.noise * torch.randn_like(drive)
            x = x + alpha * (-x + drive)
            r = act(x)
            if silence is not None:
                r = r * silence
            return x, r

        pad = torch.zeros(B, E)
        for s in range(S):
            present = (story_in[s].abs().sum(1, keepdim=True) > 0).float()     # this row is a real sentence
            for k in range(READ_STEPS):
                x, r = step(x, torch.cat([story_in[s], pad], 1))
            if self.hippo:
                if self.store_from == "words":                  # key and content in the same word code, so a
                    kk = self.words(story_in[s][:, :self.D])    # recalled container is itself the next cue
                    vv = self.words(story_in[s][:, self.D:2 * self.D])
                elif self.store_from == "input":
                    kk, vv = self.key_in(story_in[s][:, :self.D]), self.val_in(story_in[s][:, self.D:2 * self.D])
                else:
                    e = r[:, self.ec_units]
                    kk, vv = self.key(e), self.val(e)
                self.core.store(mem, kk, vv, present)
        if os.environ.get("Q_RESET"):                           # diagnostic: clear the cortex before the question
            x = torch.zeros_like(x)
        for k in range(int(os.environ.get("Q_STEPS", "2"))):
            x, r = step(x, torch.cat([q_in, pad], 1))
        go = torch.zeros(B, n0)
        go[:, -1] = 1
        rec_logits = []
        out_logits = []
        for k in range(THINK):
            x, r = step(x, torch.cat([go, rec], 1), self.ret(rec) if self.return_both else None)
            out_logits.append(self.read_stage(r) if self.answer_from == "staged" else self.read(r))
            if self.hippo:
                if self.cue_from == "input":                    # cue = the item, then whatever was recalled last
                    cue = self.cue_in(q_in[:, :self.D]) if k == 0 else self.cue_rec(rec)
                elif self.cue_from == "cortex_then_recall":     # the cortex asks once; then each recall is the next cue
                    cue = self.cue(r[:, self.ec_units]) if k == 0 else rec_raw
                    if k == 0:                                  # run 4: the cortex should reinstate the entorhinal
                        tgt = self.words(q_item).detach()   # pattern the item had when it was stored
                        self.aux_loss = (1 - F.cosine_similarity(cue, tgt, dim=-1)).mean()
                        if os.environ.get("CUE_DETACH"):        # run 6: the answer loss does not reach the cortex;
                            cue = cue.detach()                  # it learns only to reinstate the item's code
                elif self.cue_from == "words_then_recall":      # reference: the item's word code, then recall
                    cue = self.words(q_item) if k == 0 else rec_raw
                else:
                    cue = self.cue(r[:, self.ec_units])
                rec, _ = self.core.recall(mem, cue)
                rec_raw = rec
                rec_logits.append(self.ans_rec(rec))
                rec = torch.tanh(rec)                            # bounded return to cortex (ASSUMED)
        if self.answer_from == "staged":                    # run 5: trained per step to say "not yet" until the
            self.stage_logits = torch.stack(out_logits)       # place has come back, then the place; read at the end
            return self.stage_logits[-1, :, :self.n_out]
        if self.answer_from == "recall":                    # the answer can come from any recall step
            return torch.logsumexp(torch.stack(rec_logits), 0)
        if self.answer_any:                                  # the answer may come at any thinking step
            return torch.logsumexp(torch.stack(out_logits), 0)
        return self.read(r)


LAG = int(os.environ.get("STAGE_LAG", "2"))   # steps the cortex gets to carry a recall to its read-out (ASSUMED)


def staged_loss(stage_logits, y, dep, n_out):
    """Per thinking step k: "not yet" while the place has not been recalled (the place is recall number d for a
    d+1-link question, seen by the cortex one step later), the place from LAG steps after that; steps between are
    not scored."""
    T, B, _ = stage_logits.shape
    tgt = torch.full((T, B), -100, dtype=torch.long)
    for b in range(B):
        d = int(dep[b])
        tgt[:d + 1, b] = n_out
        tgt[d + 1 + LAG:, b] = int(y[b])
    return F.cross_entropy(stage_logits.reshape(T * B, -1), tgt.reshape(-1), ignore_index=-100)


_rc = np.random.default_rng(777)                 # run 7 cue words: fixed random codes, 6 + 6 (ASSUMED sizes)
CONJ_A = (_rc.standard_normal((6, 24)) / np.sqrt(24)).astype(np.float32)
CONJ_B = (_rc.standard_normal((6, 24)) / np.sqrt(24)).astype(np.float32)


def make_batch(chain, rng, B, depths):
    """chain2 stories as one row per sentence plus the question row."""
    stories = []
    for _ in range(B):
        d = int(rng.choice(depths))
        lines, q, a, _ = ws.story_v2(chain.m, rng, d)
        stories.append((lines, q, a, d))
    S = max(len(s[0]) for s in stories)
    D = chain.D
    n0 = 2 * D + 2
    st = np.zeros((S, B, n0), np.float32)
    conj = bool(os.environ.get("Q_CONJ"))
    q_in = np.zeros((B, n0 + (D if conj else 0)), np.float32)
    y = np.zeros(B, np.int64)
    dep = np.zeros(B, np.int64)
    for b, (lines, q, a, d) in enumerate(stories):
        off = S - len(lines)
        for i, l in enumerate(lines):
            w = l.rstrip(".").split()
            st[off + i, b, :D] = chain.code[w[1]]
            st[off + i, b, D:2 * D] = chain.code[w[-1]]
        item = q.rstrip("?").split()[-1]
        if conj:                                   # run 7: the question names the item only through two cue words
            i = chain.m.ITEM.index(item)           # (a, b) with (a + b) mod 6 = item, so neither word alone says
            ca = int(rng.integers(len(chain.m.ITEM)))  # which item is meant: the cortex must combine them
            q_in[b, :D], q_in[b, D:2 * D] = CONJ_A[ca], CONJ_B[(i - ca) % len(chain.m.ITEM)]
            q_in[b, n0:] = chain.code[item]        # target for the cue only (cortex never sees it)
        else:
            q_in[b, :D] = chain.code[item]
        q_in[b, 2 * D] = 1
        y[b] = chain.places.index(a)
        dep[b] = d
    return torch.tensor(st), torch.tensor(q_in), torch.tensor(y), dep


def run(condition, seed, steps, hippo=True, out_dir=".", data=None, lr=None, batch=32, eval_every=500, log=print,
        store_from="cortex", depths=None, cue_from="cortex", answer_from="cortex", tag="", pretrain=False,
        return_both=False, answer_any=False, cue_aux=0.0, mastery=False):
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("WS_THREADS", "1")))
    torch.set_flush_denormal(True)
    t0 = time.time()
    chain = ws.Chain(version=2)
    if condition.startswith("microns"):                     # run 9: neuron-level wiring of the MICrONS column
        from synth.microns_wiring import MicronsWiring
        wiring = MicronsWiring(condition=condition, seed=seed, data=data)
    else:
        wiring = Wiring(n_per_area=500, condition=condition, seed=seed, data=data)
    model = CortexHippo(wiring, chain.D, chain.n_out, seed, hippo=hippo, store_from=store_from,
                        cue_from=cue_from, answer_from=answer_from)
    model.return_both, model.answer_any = return_both, answer_any
    model.ctx.noise = float(os.environ.get("CTX_NOISE", model.ctx.noise))
    lr = float(os.environ.get("FREE_LR", "1e-3")) if condition in PER_WEIGHT else (lr or 3e-3)   # run 7 check: FREE_LR
    if pretrain:                                            # as Stage 81: CA1 -> subiculum -> EC V learns to invert
        g = torch.Generator().manual_seed(seed)             # EC III -> CA1, so recalled content comes back readable
        log(f"pretrain {hw.pretrain_loop(torch, model.core, F.normalize(torch.randn(2000, E, generator=g), dim=-1), steps=1500, seed=seed)}")
    hip = [p for n, p in model.named_parameters() if not n.startswith("ctx.")]
    opt = torch.optim.Adam([dict(params=model.ctx.parameters(), lr=lr),
                            dict(params=hip, lr=HIPPO_LR)])         # the hippocampus side at Stage 81's rate
    rng_train, rng_val = np.random.default_rng(1_000 + seed), np.random.default_rng(9_999)
    val = [make_batch(chain, rng_val, 256, depths or (0, 1, 2)) for _ in range(2)]
    curve, best_va, best_state, best_step = [], -1.0, None, None
    m_stage = 0
    stage2_from, stopped_at = None, None
    t1 = time.time()
    for step in range(1, steps + 1):
        model.train()
        if mastery:                                          # next lesson when the check set says this one is learned
            stage = max(m_stage, 0 if step <= steps // 2 else (1 if step <= 3 * steps // 4 else 2))
        else:
            stage = min(2, 3 * (step - 1) // steps)             # 1 link, then up to 2, then up to 3
        st, q, y, dep = make_batch(chain, rng_train, batch, depths or tuple(range(stage + 1)))
        model.aux_loss = torch.zeros(())
        logits = model(st, None, q)
        if answer_from == "staged":
            loss = staged_loss(model.stage_logits, y, dep, model.n_out) + cue_aux * model.aux_loss
        else:
            loss = F.cross_entropy(logits, y) + cue_aux * model.aux_loss
        opt.zero_grad()
        loss.backward()
        if os.environ.get("SEP_CLIP"):                    # run 6: clip cortex and hippocampus apart, so a cortex
            gn_c = float(torch.nn.utils.clip_grad_norm_(list(model.ctx.parameters()), 1.0))   # gradient burst
            gn_h = float(torch.nn.utils.clip_grad_norm_(hip, 1.0))                            # cannot starve the
        else:                                                                                  # hippocampus (ASSUMED)
            gn_c = float(torch.nn.utils.get_total_norm([p.grad for p in model.ctx.parameters() if p.grad is not None]))
            gn_h = float(torch.nn.utils.get_total_norm([p.grad for p in hip if p.grad is not None]))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                oks = [(model(s, None, qq).argmax(1) == yy).float() for s, qq, yy, _ in val]
                va = float(torch.cat(oks).mean())
                if mastery and m_stage < 2:
                    dd = np.concatenate([d for _, _, _, d in val])
                    cur = float(torch.cat(oks)[torch.tensor(dd == m_stage)].mean())
                    if cur >= 0.9:
                        m_stage += 1
                        log(f"mastered {m_stage} link(s) at step {step} ({cur:.3f}); next lesson")
            curve.append([step, round(va, 4)])
            if va > best_va:
                best_va, best_step = va, step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            log(f"{condition}{'' if hippo else '-nohippo'} s{seed} step {step} stage {stage} loss {loss.item():.3f} "
                f"val {va:.3f} grad ctx {gn_c:.2g} hip {gn_h:.2g} ({time.time() - t1:.0f} s)")
            if stage == 2 and stage2_from is None:
                stage2_from = step
            patience = int(os.environ.get("EARLY_STOP", "0"))  # run 8: stop once every depth is being trained and
            if patience and stage == 2 and (best_va >= 0.995 or step - max(best_step, stage2_from) >= patience * eval_every):
                stopped_at = step                                # the check set is perfect or has not improved for
                log(f"early stop at step {step} (best {best_va:.3f} at {best_step})")   # `patience` checks
                break
    train_s = time.time() - t1
    model.load_state_dict(best_state)
    model.eval()
    rng_test = np.random.default_rng(77_777)
    accs, deps, sil = [], [], []
    g = torch.Generator().manual_seed(4242)
    sil_mask = (torch.rand(model.ctx.N, generator=g) >= 0.10).float()
    with torch.no_grad():
        for _ in range(8):
            st, q, y, dep = make_batch(chain, rng_test, 256, (0, 1, 2))
            accs.append((model(st, None, q).argmax(1) == y).float())
            sil.append((model(st, None, q, silence=sil_mask).argmax(1) == y).float().mean())
            deps.append(dep)
    acc, dep = torch.cat(accs), np.concatenate(deps)
    by_depth = {f"{d + 1} recalls": round(float(acc[torch.tensor(dep == d)].mean()), 4) for d in (0, 1, 2)}
    res = dict(study="S1 run 3: wired cortex + data-wired hippocampus (side study)", condition=condition,
               hippocampus=hippo, seed=seed, task="chain2", steps=steps, batch=batch, lr=lr,
               scored_at=f"best check-set point, step {best_step}", test_accuracy=round(float(acc.mean()), 4),
               test_trials=int(acc.numel()), accuracy_by_depth=by_depth,
               accuracy_10pct_cortex_silenced=round(float(torch.stack(sil).mean()), 4), curve=curve,
               wiring=wiring.stats(), trained_numbers=sum(p.numel() for p in model.parameters()),
               train_s=round(train_s, 1), build_s=round(t1 - t0, 1))
    os.makedirs(out_dir, exist_ok=True)
    res.update(env={k: os.environ.get(k) for k in ("EC_ALL", "Q_STEPS", "CTX_NOISE", "CTX_GRU", "RATE_FN", "Q_RESET", "STAGE_LAG", "CUE_DETACH", "SEP_CLIP", "Q_CONJ", "FREE_LR", "EARLY_STOP")}, stopped_at=stopped_at, store_from=store_from, cue_from=cue_from, answer_from=answer_from, pretrain=pretrain,
               return_both=return_both, answer_any=answer_any, cue_aux=cue_aux,
               mastery=mastery)
    path = os.path.join(out_dir, f"s1h_{condition}{'' if hippo else '_nohippo'}{tag}_s{seed}.json")
    json.dump(res, open(path, "w"), indent=1)
    log(f"wrote {path}: test {res['test_accuracy']:.3f} {by_depth}")
    return res


def _one(a):
    cond, seed, steps, hippo, out = a
    return run(cond, seed, steps, hippo=hippo, out_dir=out, data=column_data())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="h01", choices=CONDITIONS + MICRONS_CONDITIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--no_hippo", action="store_true")
    ap.add_argument("--store_from", default="cortex", choices=("cortex", "input", "words"))
    ap.add_argument("--cue_from", default="cortex", choices=("cortex", "input", "cortex_then_recall", "words_then_recall"))
    ap.add_argument("--pretrain", action="store_true", help="Stage 81's read-out loop pre-training first")
    ap.add_argument("--return_both", action="store_true", help="recalls also enter 9/46d L2/3E")
    ap.add_argument("--answer_any", action="store_true", help="answer from any thinking step")
    ap.add_argument("--mastery", action="store_true", help="move to longer chains when the check set is >= 90 %%")
    ap.add_argument("--cue_aux", type=float, default=0.0,
                    help="weight of the reinstatement signal: first cue should match the item's stored code")
    ap.add_argument("--answer_from", default="cortex", choices=("cortex", "recall", "staged"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--depths", type=int, nargs="*", default=None, help="diagnostic: train and check on these only")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "s1_wired_run3"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--conditions", nargs="*", default=["h01", "rewire_matched", "shuffle", "free"])
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    if not a.all:
        run(a.condition, a.seed, a.steps, hippo=not a.no_hippo, out_dir=a.out, store_from=a.store_from,
            depths=tuple(a.depths) if a.depths else None, cue_from=a.cue_from, answer_from=a.answer_from, tag=a.tag,
            pretrain=a.pretrain, return_both=a.return_both, answer_any=a.answer_any, cue_aux=a.cue_aux,
            mastery=a.mastery)
        return
    todo = [(c, s, a.steps, not a.no_hippo, a.out) for s in a.seeds for c in a.conditions
            if not os.path.exists(os.path.join(a.out, f"s1h_{c}{'_nohippo' if a.no_hippo else ''}_s{s}.json"))]
    print(f"{len(todo)} networks to train", flush=True)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for _ in pool.imap_unordered(_one, todo):
            pass


if __name__ == "__main__":
    main()
