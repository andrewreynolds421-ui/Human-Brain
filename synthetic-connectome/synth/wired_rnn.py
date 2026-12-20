"""Side study S1: a trainable rate network whose wiring comes from the data (connectome-constrained training).

The method follows Lappalainen et al. 2024 (Nature 634, fly visual system): the data fix WHO connects to WHOM and
the SIGN of every connection; training (backpropagation through time) only sets one strength per pathway and one
time constant and bias per population, plus an input map and a read-out. Here the wiring is VEGA's:

  * 12 populations per column (L2/3, L4, L5, L6 x E / fast-spiking F / non-fast-spiking N), sized by the
    human_h01_dendritic_v2 preset's neuron counts;
  * within a column, the type-to-type connection probabilities measured from H01 (preset.conn_probs);
  * signs by Dale's law from the source population (E excites, F and N inhibit);
  * starting strengths from the Allen human synapse amplitudes (preset.PSP_matrix_mean) and starting time
    constants from the Allen membranes (preset.neuron_pop_arrays()[0]);
  * two areas, 46d -> 9/46d, joined in proportion to the macaque FLN (results/interareal_macaque_assoc.json).

Rate units, not spikes. Backpropagation is not offered as the brain's learning rule: the question is only whether the
measured wiring is a better starting structure for learning than the same parts wired differently.

Wiring conditions (all share units, population labels, input units and read-out units):
  h01          the measured wiring
  rewire       the h01 mask with each unit's in-degree and out-degree kept and partners shuffled (signs kept);
               each synapse's strength is trained per population pair of its NEW endpoints (used 556 pathway
               strengths against h01's 221 in run 1: an unfair edge)
  rewire_matched  the same rewired mask, but each synapse keeps the pathway label and starting strength of the h01
               synapse it replaced, so it trains exactly h01's 221 pathway strengths (added in run 2)
  shuffle      the 12 x 12 probability table permuted entry by entry, then a new mask drawn (density, signs kept)
  free         every weight trained, no mask, no signs (the ordinary machine-learning baseline)
  dense_dale   (run 8) every weight trained, no mask, but each unit's outgoing weights keep its Dale sign (E +, F/N -):
               free + excitation/inhibition
  dense_pathway (run 8) no mask (all pairs connected), Dale signs, Allen starting strengths, and only h01's
               per-pathway scales trained, like the wired conditions: h01 minus sparsity

ASSUMED (not in the data), labelled here as METHODS rule 5 asks:
  * between-area projections: feedforward 46d L2/3E + L5E -> 9/46d L4E + L2/3E; feedback 9/46d L5E + L6E ->
    46d L2/3E + L5E; connection probability INTER_P, scaled by FLN relative to the feedforward FLN;
  * in-degree is scaled down with the network (probabilities used as measured, not in-degrees);
  * GAIN: overall scale of the Allen amplitudes (see below);
  * step DT_MS = 10 ms; rate function softplus; weights divided by sqrt(expected in-degree) of the target population;
  * small populations get at least MIN_POP units.
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
AREAS = ("46d", "9/46d")
DT_MS = 10.0          # ASSUMED
INTER_P = 0.05        # ASSUMED: between-area connection probability for the feedforward projection
MIN_POP = 4           # ASSUMED
GAIN = float(os.environ.get("WIRED_GAIN", "1.0"))   # CALIBRATED on the spare pilot seed: Allen amplitudes are
                      # rescaled so the mean excitatory amplitude is GAIN (ratios between pathways kept as measured);
                      # with the raw mV values a signal fades ~10x per hop and nothing reaches the read-out
CONDITIONS = ("h01", "rewire", "rewire_matched", "shuffle", "free", "dense_dale", "dense_pathway")
PER_WEIGHT = ("free", "dense_dale")     # conditions that train every weight
FF_SRC, FF_TGT = ("L23E", "L5E"), ("L4E", "L23E")      # ASSUMED (laminar pattern of feedforward projections)
FB_SRC, FB_TGT = ("L5E", "L6E"), ("L23E", "L5E")       # ASSUMED (feedback)


def column_data():
    """The measured numbers this module uses, from the current preset (no simulation is run)."""
    from synth import PRESETS
    p = PRESETS["human_h01_dendritic_v2"](verbose=False)
    return dict(pops=list(p.populations), n_full=np.asarray(p.full_num_neurons, float),
                P=np.asarray(p.conn_probs, float), A=np.abs(np.asarray(p.PSP_matrix_mean, float)),
                exc=np.asarray(p.is_exc, bool), tau_m=np.asarray(p.neuron_pop_arrays()[0], float))


def fln():
    d = json.load(open(os.path.join(RESULTS, "interareal_macaque_assoc.json")))["fln_target_from_source"]
    return float(d["9/46d"]["46d"]), float(d["46d"]["9/46d"])


def _degree_preserving_rewire(mask, same_sign_groups, rng, swaps_per_edge=10):
    """Double-edge swaps (i1<-j1, i2<-j2) -> (i1<-j2, i2<-j1): every unit keeps its in- and out-degree. Swaps are
    only made between sources of the same sign group, so every unit's outgoing sign is unchanged. mask[i, j] = j -> i."""
    m = mask.copy()
    tgt, src = np.nonzero(m)
    orig = (tgt.copy(), src.copy())                          # the h01 synapse each slot started as
    E = len(tgt)
    grp = same_sign_groups[src]
    done = 0
    for _ in range(swaps_per_edge * E):
        a, b = rng.integers(0, E, 2)
        i1, j1, i2, j2 = tgt[a], src[a], tgt[b], src[b]
        if a == b or grp[a] != grp[b] or i1 == i2 or j1 == j2:
            continue
        if m[i1, j2] or m[i2, j1] or i1 == j2 or i2 == j1:
            continue
        m[i1, j1] = m[i2, j2] = False
        m[i1, j2] = m[i2, j1] = True
        src[a], src[b] = j2, j1
        done += 1
    return m, done / max(E, 1), (tgt, src, orig)


class Wiring:
    """Units, population labels, masks and starting values for one network seed and one condition."""

    def __init__(self, n_per_area=500, condition="h01", seed=0, data=None):
        assert condition in CONDITIONS
        d = data or column_data()
        rng = np.random.default_rng(seed)
        pops, P, A, exc = d["pops"], d["P"].copy(), d["A"], d["exc"]
        npop = len(pops)
        share = d["n_full"] / d["n_full"].sum()
        sizes = np.maximum(MIN_POP, np.round(share * n_per_area)).astype(int)
        self.pops, self.sizes, self.condition, self.seed = pops, sizes, condition, seed
        pop_of, area_of = [], []
        for a in range(len(AREAS)):
            for k, s in enumerate(sizes):
                pop_of += [k] * s
                area_of += [a] * s
        self.pop_of, self.area_of = np.array(pop_of), np.array(area_of)
        N = self.N = len(pop_of)
        self.group = self.area_of * npop + self.pop_of          # population index within the whole network (0..23)
        self.n_groups = len(AREAS) * npop
        self.sign = np.where(exc[self.pop_of], 1.0, -1.0)

        if condition == "shuffle":                               # permute the 144 within-column probabilities
            P = rng.permutation(P.ravel()).reshape(P.shape)
        self.P_used = P

        # within-column mask: draw j -> i with P[pop i, pop j], no self-connections
        same = self.area_of[:, None] == self.area_of[None, :]
        prob = np.where(same, P[self.pop_of][:, self.pop_of], 0.0)
        # between areas
        ff, fb = fln()
        idx = {p: k for k, p in enumerate(pops)}
        self.inter_p = {"ff": INTER_P, "fb": INTER_P * fb / ff}
        for (sa, ta, srcs, tgts, key) in ((0, 1, FF_SRC, FF_TGT, "ff"), (1, 0, FB_SRC, FB_TGT, "fb")):
            rows = (self.area_of == ta) & np.isin(self.pop_of, [idx[t] for t in tgts])
            cols = (self.area_of == sa) & np.isin(self.pop_of, [idx[s] for s in srcs])
            prob[np.ix_(rows, cols)] = self.inter_p[key]
        np.fill_diagonal(prob, 0.0)
        if condition in ("dense_dale", "dense_pathway"):        # run 8: every pair connected (strength scaled to N)
            prob = np.ones((N, N)) - np.eye(N)
        mask = rng.random((N, N)) < prob
        self.rewire_fraction = 0.0
        slots = None
        if condition in ("rewire", "rewire_matched"):
            mask, self.rewire_fraction, slots = _degree_preserving_rewire(mask, (self.sign > 0).astype(int), rng)
        if condition in PER_WEIGHT:
            mask = np.ones((N, N), bool)
            np.fill_diagonal(mask, False)
        self.mask = mask

        # starting magnitude per edge: Allen amplitude of the pathway / sqrt(expected in-degree of the target pop)
        A = A / A[np.ix_(exc, exc)].mean() * GAIN
        k_exp = np.maximum(1.0, prob.sum(1))                     # per target unit, expected number of inputs
        amp = A[self.pop_of][:, self.pop_of]
        self.base = (amp / np.sqrt(k_exp)[:, None]).astype(np.float32)
        tau = d["tau_m"][self.pop_of]
        self.alpha0 = np.clip(DT_MS / tau, 0.05, 1.0).astype(np.float32)
        # pathway label of every synapse: group(target) * n_groups + group(source); rewire_matched keeps the h01 label
        # (and starting strength) of the synapse each slot replaced
        G = self.n_groups
        self.label = (self.group[:, None] * G + self.group[None, :]).astype(np.int64)
        if condition == "rewire_matched":
            tgt, src, (ot, os_) = slots
            lab, base = self.label.copy(), self.base.copy()
            lab[tgt, src] = self.group[ot] * G + self.group[os_]
            base[tgt, src] = self.base[ot, os_]
            self.label, self.base = lab, base

    def stats(self):
        npop = len(self.pops)
        return dict(condition=self.condition, seed=self.seed, units=int(self.N), synapses=int(self.mask.sum()),
                    density=round(float(self.mask.mean()), 4), sizes=dict(zip(self.pops, map(int, self.sizes))),
                    rewired_edges_per_edge=round(self.rewire_fraction, 3), inter_p=self.inter_p,
                    pathway_params=int(self.n_groups * self.n_groups), pop_params=int(2 * self.n_groups),
                    n_pop=npop)


class WiredRNN(nn.Module):
    """x <- x + alpha * (-x + W r + b + U u + noise);  r = softplus(x);  y = V r[read-out units].
    Constrained conditions: W = mask * sign(source) * base * exp(g[group(target), group(source)]); trained g,
    alpha (through a logit), b (per population), U, V. Condition 'free': W is a free dense matrix."""

    def __init__(self, wiring, n_in, n_out, in_pop="L4E", out_pop="L5E", noise=0.05):
        super().__init__()
        w = wiring
        self.free = w.condition in PER_WEIGHT
        self.dale = w.condition == "dense_dale"
        self.N, self.noise = w.N, noise
        self.register_buffer("mask", torch.tensor(w.mask, dtype=torch.float32))
        self.register_buffer("signed_base", torch.tensor(w.base * w.sign[None, :], dtype=torch.float32))
        self.register_buffer("group", torch.tensor(w.group, dtype=torch.long))
        self.register_buffer("label", torch.tensor(w.label, dtype=torch.long))
        G = w.n_groups
        if self.free:
            init = torch.randn(w.N, w.N) * (1.0 / math.sqrt(w.N))
            if self.dale:                                    # run 8: magnitudes trained, signs fixed by source unit;
                sign = torch.tensor(w.sign, dtype=torch.float32)  # inhibitory columns scaled up so E and I start
                n_e, n_i = float((sign > 0).sum()), float((sign < 0).sum())   # balanced (ASSUMED)
                self.register_buffer("dale_sign", sign * torch.where(sign > 0, 1.0, n_e / n_i))
                mag = init.abs().clamp_min(1e-4)
                init = torch.log(torch.expm1(mag))           # softplus^-1, so softplus(W_free) starts at |init|
            self.W_free = nn.Parameter(init * self.mask)
        else:
            self.g = nn.Parameter(torch.zeros(G, G))
        a0 = torch.tensor(w.alpha0)
        grp_alpha = torch.zeros(G)
        for k in range(G):
            sel = torch.tensor(w.group == k)
            if sel.any():
                grp_alpha[k] = a0[sel].mean()
        self.alpha_logit = nn.Parameter(torch.logit(grp_alpha.clamp(0.05, 0.95)))
        self.bias = nn.Parameter(torch.zeros(G))
        k_in = w.pops.index(in_pop)
        k_out = w.pops.index(out_pop)
        if hasattr(w, "in_idx"):                                 # single-column wirings (MICrONS) name their own
            self.register_buffer("in_units", torch.tensor(w.in_idx))     # input and read-out units
            self.register_buffer("out_units", torch.tensor(w.out_idx))
        else:
            self.register_buffer("in_units", torch.tensor(np.nonzero((w.area_of == 0) & (w.pop_of == k_in))[0]))
            self.register_buffer("out_units", torch.tensor(np.nonzero((w.area_of == 1) & (w.pop_of == k_out))[0]))
        self.U = nn.Linear(n_in, len(self.in_units), bias=False)
        self.V = nn.Linear(len(self.out_units), n_out)

    def weight(self):
        if self.free:
            if self.dale:
                return self.mask * F.softplus(self.W_free) * self.dale_sign[None, :]
            return self.W_free * self.mask
        gg = self.g.reshape(-1)[self.label]
        return self.mask * self.signed_base * torch.exp(gg)

    def forward(self, u, silence=None, return_rates=False):
        """u: (T, B, n_in) -> logits (T, B, n_out). silence: optional (N,) 0/1 tensor, 0 = unit held at zero."""
        T, B, _ = u.shape
        W = self.weight()
        alpha = torch.sigmoid(self.alpha_logit)[self.group]
        b = self.bias[self.group]
        x = torch.zeros(B, self.N, device=u.device)
        outs, rates = [], []
        for t in range(T):
            r = F.softplus(x)
            if silence is not None:
                r = r * silence
            inp = torch.zeros(B, self.N, device=u.device).index_add(1, self.in_units, self.U(u[t]))
            drive = r @ W.T + b + inp
            if self.training and self.noise:
                drive = drive + self.noise * torch.randn_like(drive)
            x = x + alpha * (-x + drive)
            r = F.softplus(x)
            if silence is not None:
                r = r * silence
            outs.append(self.V(r[:, self.out_units]))
            if return_rates:
                rates.append(r)
        y = torch.stack(outs)
        return (y, torch.stack(rates)) if return_rates else y

    def n_trained(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def n_trained_inside(self):
        """Trained numbers inside the network (not the input map or read-out)."""
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith(("U.", "V.")))
