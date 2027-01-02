"""A simulated culture of human/mouse cortical neurons on an electrode chip (Stage 145).

Nothing here is wired by hand or by a connectome. Cells are scattered on a chip, put out neurites, and connect where
neurites overlap. How far a cell grows depends on its own activity (too quiet: grow; too active: pull back). What the
culture does afterwards comes from that wiring plus spike-timing plasticity.

  cells       leaky integrate-and-fire, 80 % excitatory, slow after-hyperpolarisation, uneven intrinsic drive
  synapses    AMPA + NMDA, GABA-A, lognormal weights, distance delays, short-term depression (Tsodyks & Markram 1997)
  growth      activity-dependent neurite fields (Van Ooyen & Van Pelt 1994); GABA turns from exciting to inhibiting
              as the culture matures (Ben-Ari 2002)
  learning    pair STDP on excitatory->excitatory synapses (Bi & Poo 1998), weakening that levels off for strong
              synapses so strengths stay lognormal (log-STDP, Gilson & Fukai 2011); synaptic scaling (Turrigiano 1998)
  chip        32 x 32 electrodes; a pulse makes cells near the electrode fire, an electrode hears cells near it

Scale: about 1,000 cells stand in for the tens of thousands a real chip sits under. Growth steps are not days.
"""
from __future__ import annotations

import numpy as np
from numba import njit

E_AMPA, V_REST, V_TH, V_RESET = 0.0, -65.0, -50.0, -60.0
MAX_DELAY = 24          # ms


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True, fastmath=True)
def _run(T, t0, V, ge, gn, gi, ahp, ref, xr, tr_pre, tr_post, buf_e, buf_i, is_e, drive, e_gaba,
         out_ptr, out_post, out_delay, w, in_ptr, in_syn, in_pre, plastic, a_plus, a_minus, w_max, w_ref, elig, tau_pair, tag_minus,
         block_glu, block_gaba, noise, U, tau_rec, b_ahp, tau_ahp,
         st_t, st_e, el_ptr, el_cell, el_p, sp_t, sp_i):
    """Advance T ms. Pulses (st_t, st_e) are sorted times within the chunk. Returns the number of spikes."""
    N = V.size
    d_e, d_n, d_i = np.exp(-1 / 5.0), np.exp(-1 / 80.0), np.exp(-1 / 10.0)
    d_a, d_p = np.exp(-1 / tau_ahp), np.exp(-1 / tau_pair)
    n_sp, k_st = 0, 0
    forced = np.zeros(N, np.bool_)
    for t in range(T):
        slot = (t0 + t) % MAX_DELAY
        forced[:] = False
        while k_st < st_t.size and st_t[k_st] <= t:
            e = st_e[k_st]
            for j in range(el_ptr[e], el_ptr[e + 1]):
                if np.random.random() < el_p[j]:
                    forced[el_cell[j]] = True
            k_st += 1
        first = n_sp
        for i in range(N):
            ge[i] = ge[i] * d_e + buf_e[slot, i]
            gn[i] = gn[i] * d_n + 0.15 * buf_e[slot, i]
            gi[i] = gi[i] * d_i + buf_i[slot, i]
            buf_e[slot, i] = 0.0
            buf_i[slot, i] = 0.0
            ahp[i] *= d_a
            xr[i] += (1 - xr[i]) / tau_rec
            tr_pre[i] *= d_p
            tr_post[i] *= d_p
            if ref[i] > 0:
                ref[i] -= 1
                continue
            v = V[i]
            mg = 1 / (1 + 0.28 * np.exp(-0.062 * v)) if gn[i] > 1e-4 else 0.0
            dv = (V_REST - v + drive[i]) + (ge[i] + gn[i] * mg) * (E_AMPA - v) + gi[i] * (e_gaba - v) \
                + ahp[i] * (-80.0 - v)
            v += dv / 20.0 + noise * np.random.normal()
            if v >= V_TH or forced[i]:
                v = V_RESET
                ref[i] = 3
                if n_sp < sp_t.size:
                    sp_t[n_sp] = t0 + t
                    sp_i[n_sp] = i
                    n_sp += 1
            V[i] = v
        for s in range(first, n_sp):
            i = sp_i[s]
            ahp[i] += b_ahp
            rel = U * xr[i]
            xr[i] -= rel
            gain = rel / U
            if is_e[i]:
                if not block_glu:
                    for k in range(out_ptr[i], out_ptr[i + 1]):
                        buf_e[(slot + out_delay[k]) % MAX_DELAY, out_post[k]] += w[k] * gain
            elif not block_gaba:
                for k in range(out_ptr[i], out_ptr[i + 1]):
                    buf_i[(slot + out_delay[k]) % MAX_DELAY, out_post[k]] += w[k] * gain
            if plastic == 2 and not block_glu and is_e[i]:           # dopamine-gated: only tag the synapse
                for q in range(in_ptr[i], in_ptr[i + 1]):
                    elig[in_syn[q]] += tr_pre[in_pre[q]]
                if tag_minus > 0:                                    # fired after the other cell: no cause, so untag
                    for k in range(out_ptr[i], out_ptr[i + 1]):
                        if is_e[out_post[k]]:
                            elig[k] -= tag_minus * tr_post[out_post[k]]
            if plastic == 1 and not block_glu and is_e[i]:
                for k in range(out_ptr[i], out_ptr[i + 1]):          # post fired before this pre: weaken
                    j = out_post[k]
                    if is_e[j]:
                        r = w[k] / w_ref
                        w[k] -= a_minus * w_ref * (r if r < 1 else 1 + np.log(1 + 5 * (r - 1)) / 5) * tr_post[j]
                for q in range(in_ptr[i], in_ptr[i + 1]):            # pre fired before this post: strengthen
                    k = in_syn[q]
                    w[k] = min(w_max, w[k] + a_plus * w_ref * np.exp(-w[k] / (w_ref * 20)) * tr_pre[in_pre[q]])
        for s in range(first, n_sp):
            tr_pre[sp_i[s]] += 1
            tr_post[sp_i[s]] += 1
    return n_sp


class Culture:
    """One culture on one chip."""

    def __init__(self, seed=0, n=1000, diameter=2000.0, frac_inh=0.2, w_e=0.09, w_i=0.35, p_max=0.35,
                 set_rate=1.0, a_plus=0.015, a_minus=0.018, noise=0.55, U=0.35, tau_rec=800.0,
                 b_ahp=0.03, tau_ahp=1500.0, drive_mu=8.0, drive_sd=3.0):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.seed, self.n = seed, n
        ang, rad = r.uniform(0, 2 * np.pi, n), diameter / 2 * np.sqrt(r.random(n))
        self.pos = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
        self.is_e = r.random(n) > frac_inh
        self.D = np.sqrt(((self.pos[:, None] - self.pos[None]) ** 2).sum(-1))
        self.u = r.random((n, n))                       # each pair's own threshold: wiring persists while growing
        self.w0 = np.where(self.is_e[:, None], w_e, w_i) * r.lognormal(-0.32, 0.8, (n, n))
        self.w_e, self.w_max = w_e, 10 * w_e
        self.radius = np.full(n, 30.0)                  # neurite reach, um
        self.p_max, self.set_rate = p_max, set_rate
        self.a_plus, self.a_minus, self.noise = a_plus, a_minus, noise
        self.U, self.tau_rec, self.b_ahp, self.tau_ahp = U, tau_rec, b_ahp, tau_ahp
        self.drive = r.normal(drive_mu, drive_sd, n)
        self.e_gaba = -45.0
        self.block_glu = self.block_gaba = False
        self.t = 0
        self.V = np.full(n, V_REST)
        for k in "ge gn gi ahp tr_pre tr_post".split():
            setattr(self, k, np.zeros(n))
        self.xr, self.ref = np.ones(n), np.zeros(n, np.int64)
        self.buf_e, self.buf_i = np.zeros((MAX_DELAY, n)), np.zeros((MAX_DELAY, n))
        self.W = np.zeros((n, n))
        self._chip(diameter)
        self.wire()
        _seed(seed + 1)

    # ------------------------------------------------------------- chip
    def _chip(self, diameter, side=32, reach=100.0, hear=50.0):
        # a pulse also fires passing axons, so it recruits ~10 cells, more than an electrode can hear
        g = (np.arange(side) + 0.5) / side * diameter - diameter / 2
        self.el_pos = np.array([(x, y) for y in g for x in g])
        d = np.sqrt(((self.el_pos[:, None] - self.pos[None]) ** 2).sum(-1))
        p = np.exp(-(d / reach) ** 2)
        ptr, cell, pr = [0], [], []
        for e in range(len(g) ** 2):
            k = np.flatnonzero(p[e] > 0.05)
            cell.extend(k); pr.extend(p[e, k]); ptr.append(len(cell))
        self.el_ptr, self.el_cell, self.el_p = np.array(ptr), np.array(cell, np.int64), np.array(pr)
        self.heard = [np.flatnonzero(d[e] < hear) for e in range(len(d))]

    # ----------------------------------------------------------- wiring
    def connection_prob(self):
        """Overlap of the two cells' neurite fields, as a Gaussian of distance over joint reach."""
        R = self.radius[:, None] + self.radius[None]
        return self.p_max * np.exp(-(self.D / R) ** 2)

    def wire(self):
        """(Re)build the synapse lists; existing synapses keep the weight they have learned."""
        if hasattr(self, "w"):
            self.W[self.pre, self.post] = self.w
        on = self.u < self.connection_prob()
        np.fill_diagonal(on, False)
        new = on & (self.W == 0)
        self.W[new] = self.w0[new]
        self.W[~on] = 0
        pre, post = np.nonzero(on)
        self.pre, self.post = pre, post
        self.w = self.W[pre, post].copy()
        self._index()

    def _index(self):
        """Look-up tables for the synapse list, which must be sorted by sending cell."""
        pre, post = self.pre, self.post
        self.out_ptr = np.r_[0, np.cumsum(np.bincount(pre, minlength=self.n))]
        self.delay = np.clip(1 + self.D[pre, post] / 300.0, 1, MAX_DELAY - 1).astype(np.int64)  # 0.3 m/s + synapse
        self.ee = self.is_e[pre] & self.is_e[post]
        k = np.flatnonzero(self.ee)
        k = k[np.argsort(post[k], kind="stable")]
        self.in_syn, self.in_pre = k, pre[k]
        self.in_ptr = np.r_[0, np.cumsum(np.bincount(post[k], minlength=self.n))]

    def turnover(self, rng, weak=0.2, reach=400.0, start=0.5):
        """Excitatory links weaker than `weak` (x the usual strength) are dropped and as many new ones sprout.

        Each cell keeps its number and total strength of inputs. New partners are drawn by distance with the reach of
        the grown culture (two neurite fields of about 200 um), and start at `start` x the usual strength
        (spine turnover: Holtmaat & Svoboda 2009). After this, `wire()` must not be called again.
        """
        old = np.flatnonzero(self.ee & (self.w < weak * self.w_e))
        linked = np.zeros((self.n, self.n), bool)
        linked[self.pre, self.post] = True
        for k in old:
            j = self.post[k]
            p = np.exp(-(self.D[:, j] / reach) ** 2) * (self.is_e & ~linked[:, j])
            p[j] = 0
            i = rng.choice(self.n, p=p / p.sum())
            linked[i, j] = True
            self.pre[k], self.w[k] = i, start * self.w_e
        o = np.lexsort((self.post, self.pre))
        self.pre, self.post, self.w = self.pre[o], self.post[o], self.w[o]
        self._index()
        if getattr(self, "elig", None) is not None:                 # keep each cell's input total; clear old tags
            self.elig = np.zeros(len(self.w))
            t = np.bincount(self.post[self.ee], self.w[self.ee], self.n)
            self.w[self.ee] = np.minimum(self.w[self.ee] * (self.in_total / np.maximum(t, 1e-9))[self.post[self.ee]], self.w_max)
        return len(old)

    # --------------------------------------------------------- activity
    def run(self, ms, pulses=(), plastic=True):
        """Run `ms` milliseconds with pulses [(time in this chunk, electrode), ...]. Returns spikes (times, cells).

        plastic: False = fixed synapses, True = every spike pairing counts (STDP), "dopamine" = pairings only leave a
        fading tag on the synapse, which `dopamine()` turns into a lasting change.
        """
        mode = 2 if plastic == "dopamine" else int(plastic)
        if mode == 2:
            if getattr(self, "elig", None) is None or len(self.elig) != len(self.w):
                self.elig = np.zeros(len(self.w))
                self.in_total = np.bincount(self.post[self.ee], self.w[self.ee], self.n)
            self.elig *= np.exp(-ms / self.tau_elig)
        elig = self.elig if mode == 2 else np.zeros(0)
        ms = int(ms)
        if len(pulses):
            p = np.asarray(sorted(pulses), np.int64)
            st_t, st_e = p[:, 0].copy(), p[:, 1].copy()
        else:
            st_t = st_e = np.zeros(0, np.int64)
        cap = int(ms * self.n * 0.1) + 2000
        sp_t, sp_i = np.empty(cap, np.int64), np.empty(cap, np.int64)
        m = _run(ms, self.t, self.V, self.ge, self.gn, self.gi, self.ahp, self.ref, self.xr, self.tr_pre, self.tr_post,
                 self.buf_e, self.buf_i, self.is_e, self.drive, self.e_gaba, self.out_ptr, self.post, self.delay, self.w,
                 self.in_ptr, self.in_syn, self.in_pre, mode, self.a_plus, self.a_minus, self.w_max, self.w_e, elig,
                 self.tau_pair if mode == 2 else 20.0, self.tag_minus,
                 self.block_glu, self.block_gaba, self.noise, self.U, self.tau_rec, self.b_ahp, self.tau_ahp,
                 st_t, st_e, self.el_ptr, self.el_cell, self.el_p, sp_t, sp_i)
        t0, self.t = self.t, self.t + ms
        return sp_t[:m] - t0, sp_i[:m]

    tau_elig = 1000.0                                   # ms a tag lasts
    tau_pair = 20.0                                     # ms: how close two spikes must be to leave a tag
    tag_minus = 0.0                                     # how much the reverse order (after, not before) takes away

    only_unusual = False

    def dopamine(self, da, eta):
        """Dopamine above (+) or below (-) its usual level: tagged synapses change, in proportion to tag and dopamine.

        The rule of learning/rstdp.py (Izhikevich 2007): strengthen-only tags, and each cell's total input held fixed.
        """
        ee, tag = self.ee, self.elig
        if self.only_unusual:                           # credit a tag only for being above or below the link's usual tag
            if getattr(self, "usual_tag", None) is None or len(self.usual_tag) != len(tag):
                self.usual_tag = tag.copy()
            tag = tag - self.usual_tag
            self.usual_tag += 0.05 * tag
        w = np.clip(self.w[ee] + eta * self.w_e * da * tag[ee], 0, self.w_max)
        total = np.bincount(self.post[ee], w, self.n)
        self.w[ee] = np.minimum(w * (self.in_total / np.maximum(total, 1e-9))[self.post[ee]], self.w_max)

    def scale(self, rates, eta=0.05):
        """Synaptic scaling: cells that fire too little strengthen all their excitatory inputs, and the reverse."""
        f = 1 + eta * np.clip(1 - rates / self.set_rate, -1, 1)
        self.w[self.ee] *= f[self.post[self.ee]]
        np.clip(self.w, 0, np.where(self.ee, self.w_max, np.inf), out=self.w)

    def grow(self, steps=30, sec=20, speed=12.0, log=None):
        """Let the culture mature. Each step: fire freely, then grow or retract neurites by activity, then rewire."""
        for s in range(steps):
            self.e_gaba = -45.0 - 27.0 / (1 + np.exp(-(s - steps * 0.4) / (steps * 0.08)))
            t, i = self.run(sec * 1000)
            rates = np.bincount(i, minlength=self.n) / sec
            if log is not None:
                log.append(dict(step=s, radius=float(self.radius.mean()), synapses=int(self.w.size),
                                **describe(t, i, self.n, sec * 1000)))
            self.radius = np.clip(self.radius + speed * np.tanh(1 - rates / self.set_rate), 10, 400)
            self.scale(rates)
            self.wire()
        return self


def describe(t, i, n, ms, bin_ms=10):
    """Population numbers a lab reports: rate, share of cells active, network bursts."""
    rate = np.bincount(i, minlength=n) / (ms / 1000)
    pop = np.bincount(t // bin_ms, minlength=ms // bin_ms)[: ms // bin_ms].astype(float)
    k = np.exp(-0.5 * (np.arange(-10, 11) / 3.0) ** 2); k /= k.sum()
    sm = np.convolve(pop, k, "same") / n / (bin_ms / 1000)           # Hz per cell
    hi = sm > max(5 * np.median(sm), 4.0)
    ed = np.flatnonzero(np.diff(np.r_[0, hi.astype(int), 0]))
    on, off = ed[::2] * bin_ms, ed[1::2] * bin_ms
    part = [len(np.unique(i[(t >= a) & (t < b)])) / n for a, b in zip(on, off)]
    keep = np.array([p > 0.2 for p in part], bool)
    on, off = on[keep], off[keep]
    return dict(rate=float(rate.mean()), rate_median=float(np.median(rate)), active=float((rate > 0.05).mean()),
                bursts_per_min=float(len(on) / (ms / 60000)),
                burst_ms=float(np.median(off - on)) if len(on) else None,
                ibi_s=float(np.median(np.diff(on)) / 1000) if len(on) > 1 else None)


def grown(seed, cache="results/organoid/cache_ckpt", **kw):
    """A mature culture, grown once per seed and kept on disk (git-ignored)."""
    import pickle
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / cache / f"culture_{seed}.pkl"
    if kw or not f.exists():
        log = []
        c = Culture(seed, **kw).grow(log=log)
        c.log = log
        if kw:
            return c
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(c))
    _seed(seed + 1)
    return pickle.loads(f.read_bytes())
