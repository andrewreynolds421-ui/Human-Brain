"""Stage 137: reward and punishment for the language networks, from a mesocorticolimbic dopamine circuit.

VEGA's reading, memory and answer networks have learned by correction alone (CHARTER.md: "the language networks learn
by correction only"). The spiking model has had a dopamine circuit since Stages 25-31 (synth/basal_ganglia.py:
DopamineSystem - SNc/VTA cells, a primary-reward input, a lateral habenula -> RMTg punishment input, a striosomal
critic; learning/rstdp.py: dopamine-gated three-factor plasticity), but it only ever trained the spiking model and, from
Stage 130, the choice of lessons. Stage 96 tried reward on the language networks once, as a policy gradient on hard
recall choices, and it hurt. This module is a different form: the same circuit's signal, used the way dopamine is used
in the brain - as a teaching signal that gates how much is learned and pushes actions up or down - while correction
stays.

Parts and their brain references (one number per question, every lesson; switched on with DOPA=1 in hippo_events.py):

* Reward / punishment (lateral hypothalamus + PPTg reward input; lateral habenula -> RMTg punishment input;
  Matsumoto & Hikosaka 2007, Jhou et al. 2009). The outcome is the answer VEGA actually says, marked the way the
  tests mark it: right = reward 1, wrong = punishment (reward 0).
* Critic (striosomes / ventral striatum - nucleus accumbens; Gerfen 1984, Crittenden et al. 2016, O'Doherty et al.
  2004). It reads the prefrontal state VEGA answers from and how sure the answer is, and predicts the chance of reward.
  Its input is cut from the language networks' gradient (it learns from them, they do not learn to please it).
* VTA dopamine (Schultz, Dayan & Montague 1997). delta = reward - prediction. A burst when the outcome is better than
  expected, a pause when worse. The pause is shallower than the burst: dopamine cells fire at 4-5 spikes/s, so they
  can only fall by about that much (the spiking DopamineSystem measures +1 for an unpredicted reward, -0.9 for an
  unpredicted error); DOPA_FLOOR = 0.9 is that ratio.
* Mesocortical / mesolimbic gating (dopamine-gated plasticity in cortex and hippocampus; Reynolds, Hyland & Wickens
  2001, Lisman & Grace 2005, Fremaux & Gerstner 2016). Each lesson's correction is weighted by 1 + DOPA_GAIN * |delta|,
  renormalised to a batch mean of 1 so the overall learning rate is the same as without dopamine: surprises (an
  unexpected success, an unexpected failure) are learned more, outcomes it already predicted less.
* Striatal action learning, D1 "go" and D2 "no-go" (Frank 2004; Shen et al. 2008). The answer it said is pushed up by
  a burst and down by a pause: loss -DOPA_ACT * delta * log p(said). A confident wrong answer is punished directly,
  which correction alone does not do (correction only pulls the right answer up).

ASSUMED / stand-ins, stated: this is a rate copy of the circuit, not the spiking cells (a brian2 run per question would
take several seconds, 60,000 batches); the critic is a small two-layer network, not a three-factor striosome; DOPA_GAIN, DOPA_ACT
and the critic's size and learning rate are round numbers, not fitted; the "probability of what it said" under copy
answers counts only the route it was said by (list or copy). Temporal difference within a question (dopamine moving
from the outcome to the cue) is not modelled; the critic's prediction plays the cue's part.
"""
import os

import numpy as np
import torch
import torch.nn as nn

GAIN = float(os.environ.get("DOPA_GAIN", 1.0))    # ASSUMED: how much a full-size surprise adds to a lesson's weight
ACT = float(os.environ.get("DOPA_ACT", 0.3))      # ASSUMED: weight of the D1/D2 push on the said answer
FLOOR = float(os.environ.get("DOPA_FLOOR", 0.9))  # the pause's depth relative to the burst (spiking DopamineSystem: -0.9 vs +1)
CRIT_LR = float(os.environ.get("DOPA_CRIT_LR", 1e-3))


class Mesolimbic:
    def __init__(self, din, seed=0):
        g = torch.Generator().manual_seed(1370 + seed)
        self.critic = nn.Sequential(nn.Linear(din + 3, 64), nn.Tanh(), nn.Linear(64, 1))
        with torch.no_grad():
            for p in self.critic.parameters(): p.copy_(torch.randn(p.shape, generator=g) * (0.05 if p.dim() > 1 else 0.0))
        self.opt = torch.optim.Adam(self.critic.parameters(), lr=CRIT_LR)
        self.log = dict(blocks=[]); self._acc = self._new()

    @staticmethod
    def _new(): return dict(n=0, right=0.0, pred=0.0, burst=0.0, pause=0.0, n_burst=0, n_pause=0, w_max=0.0, sq=0.0)

    @staticmethod
    def features(ctx, lg, gate=None):
        """what the critic reads: the prefrontal state the answer comes from, and how sure the answer is (detached)"""
        p = torch.softmax(lg.detach(), -1); ent = -(p * torch.log(p + 1e-9)).sum(-1, keepdim=True) / np.log(max(2, p.shape[1]))
        g = gate.detach()[:, None] if gate is not None else torch.zeros(len(lg), 1)
        return torch.cat([ctx.detach(), p.max(-1, keepdim=True).values, ent, g], -1)

    def step(self, feat, right, logp_said):
        """one lesson batch. feat: (B, din+3) detached; right: (B,) bool numpy; logp_said: (B,) log-probability of the
        answer it said, with gradient. Returns (per-lesson weights for the correction, the D1/D2 loss, delta)."""
        r = torch.tensor(np.asarray(right, dtype=np.float32))
        v_logit = self.critic(feat)[:, 0]; v = torch.sigmoid(v_logit)
        crit_loss = nn.functional.binary_cross_entropy_with_logits(v_logit, r)
        self.opt.zero_grad(); crit_loss.backward(); self.opt.step()
        v = v.detach(); delta = r - v
        delta = torch.where(delta < 0, FLOOR * delta, delta)                       # the pause cannot go as deep as the burst
        w = 1.0 + GAIN * delta.abs(); w = w / w.mean()
        act = -(ACT * delta * logp_said).mean() if ACT > 0 else logp_said.sum() * 0
        a = self._acc; b = len(r); a["n"] += b; a["right"] += float(r.sum()); a["pred"] += float(v.sum()); a["sq"] += float(((v - r) ** 2).sum())
        pos, neg = delta > 0, delta < 0
        a["burst"] += float(delta[pos & (r > 0)].sum()); a["n_burst"] += int((pos & (r > 0)).sum())
        a["pause"] += float(delta[neg].sum()); a["n_pause"] += int(neg.sum()); a["w_max"] = max(a["w_max"], float(w.max()))
        return w, act, delta

    def block(self, questions):
        """close a logging block (every 1,000 steps): the Schultz signature is the burst to reward shrinking as the critic
        learns to predict it, while errors still pause the cells"""
        a = self._acc
        if a["n"]:
            self.log["blocks"].append(dict(questions=questions, right=round(a["right"] / a["n"], 4), predicted=round(a["pred"] / a["n"], 4),
                                           critic_brier=round(a["sq"] / a["n"], 4),
                                           burst_on_reward=round(a["burst"] / max(1, a["n_burst"]), 4),
                                           pause_mean=round(a["pause"] / max(1, a["n_pause"]), 4),
                                           max_weight=round(a["w_max"], 3)))
        self._acc = self._new()

    def summary(self):
        return dict(self.log, settings=dict(gain=GAIN, act=ACT, floor=FLOOR, critic_lr=CRIT_LR))

    def state(self): return dict(critic=self.critic.state_dict(), opt=self.opt.state_dict(), log=self.log)

    def load(self, z): self.critic.load_state_dict(z["critic"]); self.opt.load_state_dict(z["opt"]); self.log = z["log"]


# Stage 139: dopamine for learning progress. Dopamine cells also fire for information and for getting better, not only
# for food or a right answer (Bromberg-Martin & Hikosaka 2009; intrinsic motivation by learning progress, Oudeyer &
# Kaplan 2007; Gottlieb et al. 2013; Stage 130 already rewards VEGA's lesson choice by progress on a quiz). Here the
# progress of a lesson is measured directly: how much the lesson's own loss on the right answer fell when VEGA learned
# from it (loss before the update minus loss after it, on the same lesson). A second critic predicts the progress
# expected from the lesson; delta_lp = progress - prediction. A burst (better learning than expected) consolidates that
# lesson once more: an extra update on it weighted by delta_lp (the synapses it just used still carry an eligibility
# trace, and the late dopamine strengthens them; Yagishita et al. 2014). A pause does nothing (no unlearning).
# ASSUMED: progress measured every LP_EVERY-th lesson (an extra pass costs time); progress scaled by a running mean
# of its size and squashed with tanh; LP_W = 1.
LP_EVERY = int(os.environ.get("DOPA_LP_EVERY", 4))
LP_W = float(os.environ.get("DOPA_LP_W", 1.0))


class Progress:
    def __init__(self, din, seed=0):
        g = torch.Generator().manual_seed(1390 + seed)
        self.critic = nn.Sequential(nn.Linear(din + 3, 64), nn.Tanh(), nn.Linear(64, 1))
        with torch.no_grad():
            for p in self.critic.parameters(): p.copy_(torch.randn(p.shape, generator=g) * (0.05 if p.dim() > 1 else 0.0))
        self.opt = torch.optim.Adam(self.critic.parameters(), lr=CRIT_LR); self.scale = None
        self.log = dict(blocks=[]); self._acc = dict(n=0, prog=0.0, pos=0, burst=0.0, pred=0.0)

    def step(self, feat, before, after, valid):
        """before / after: per-lesson loss on the right answer (detached, before and after the update); valid: lessons whose
        answer VEGA can give. Returns the consolidation weights max(0, delta_lp) (zero where not valid)."""
        raw = (before - after) * valid
        m = float(raw[valid > 0].abs().mean()) if bool((valid > 0).any()) else 0.0
        self.scale = m if self.scale is None else 0.99 * self.scale + 0.01 * m
        prog = torch.tanh(raw / (self.scale + 1e-6))
        v = self.critic(feat)[:, 0]; cl = (((v - prog) ** 2) * valid).sum() / valid.sum().clamp(min=1)
        self.opt.zero_grad(); cl.backward(); self.opt.step()
        d = (prog - v.detach()) * valid; c = d.clamp(min=0)
        a = self._acc; a["n"] += int(valid.sum()); a["prog"] += float(prog.sum()); a["pos"] += int((c > 0).sum()); a["burst"] += float(c.sum()); a["pred"] += float((v.detach() * valid).sum())
        return c

    def block(self, questions):
        a = self._acc
        if a["n"]:
            self.log["blocks"].append(dict(questions=questions, progress=round(a["prog"] / a["n"], 4), predicted=round(a["pred"] / a["n"], 4),
                                           share_burst=round(a["pos"] / a["n"], 4), burst_mean=round(a["burst"] / max(1, a["pos"]), 4), scale=round(self.scale or 0, 5)))
        self._acc = dict(n=0, prog=0.0, pos=0, burst=0.0, pred=0.0)

    def state(self): return dict(critic=self.critic.state_dict(), opt=self.opt.state_dict(), log=self.log, scale=self.scale)

    def load(self, z): self.critic.load_state_dict(z["critic"]); self.opt.load_state_dict(z["opt"]); self.log = z["log"]; self.scale = z["scale"]
