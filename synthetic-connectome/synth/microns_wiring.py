"""Neuron-level wiring from the MICrONS mouse VISp column (S1 step 2; Andrew, 20 Dec 2026: "base it off MICrONS").

Data (public, s3://bossdb-open-data/iarpa_microns/minnie/minnie65/):
  * cell_types/allen_visp_column_soma_coarse_types_v1.csv: the 1,347 neurons (1,185 E, 162 I) of the fully typed
    column, matched by exact soma position to nucleus_detection/nucleus_detection_v0.csv for their segment (root) ids;
  * synapse_graph/synapses_pni_2.csv (automatic segmentation, not proofread): every synapse whose pre- AND
    postsynaptic root are column neurons, summed per ordered pair (count and total cleft size).
  Prepared by scripts/microns/prepare.py into data/microns_column.npz.

Newest data (used by default): the v1412 proofread static release, gs://mat_dbs/public/minnie65_phase3_v1/v1412/
(allen_v1_column_types_slanted_ref = fine types of the column; connections_with_nuclei = neuron-to-neuron synapse
counts and summed sizes), packed by scripts/microns/prepare.py pack1412 into data/microns_column_v1412.npz.
Inhibitory types: basket cells -> Allen "F" populations, Martinotti / bipolar / neurogliaform -> "N" (ASSUMED).

Conditions (all units, same populations, input units = L4 E cells, read-out units = L5 E cells):
  microns         the measured partners; each connection's starting strength = Allen pathway amplitude x its
                  measured total cleft size / the mean (synapse size as the strength proxy: ASSUMED)
  microns_rewire  degree-preserving rewire of the measured mask (each neuron keeps its in- and out-degree and its
                  E/I sign); each moved connection keeps the pathway label and strength of the one it replaced
  microns_table   a new mask drawn from the column's own measured type-to-type connection probabilities
                  (8 x 8: L2/3, L4, L5, L6 x E/I), strength factor 1: what a cell-type table keeps of this tissue
Trained numbers as in the H01 conditions: per-pathway scales, per-population time constants and biases, U, V.

ASSUMED: layer borders from soma depth (y, um): L2/3 < 580 <= L4 < 720 <= L5 < 880 <= L6 (from the E-cell density
dip and the large L5 nuclei; the 4 cells above 400 um, L1, are counted with L2/3); all inhibitory cells use the
Allen "F" (fast-spiking) amplitudes and time constants; mouse data, not human.
"""
import os

import numpy as np

from .wired_rnn import DT_MS, GAIN, column_data, _degree_preserving_rewire

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "microns_column_v1412.npz")   # proofread; v117 file kept for reference
LAYER_EDGES = (580.0, 720.0, 880.0)       # ASSUMED, um
CONDITIONS = ("microns", "microns_rewire", "microns_table")


class MicronsWiring:
    def __init__(self, condition="microns", seed=0, path=DATA, data=None):
        assert condition in CONDITIONS
        z = np.load(path)
        y, exc, pre, post, size = z["y_um"], z["exc"].astype(bool), z["pre"], z["post"], z["size"]
        d = data or column_data()
        rng = np.random.default_rng(seed)
        N = self.N = len(y)
        pops = list(d["pops"])                                   # L23E L23F L23N L4E ... (12)
        lname = ("L23", "L4", "L5", "L6")
        if "pop" in z:                                           # v1412 file: populations from the fine cell types
            self.pop_of = np.array([pops.index(str(p)) for p in z["pop"]])
            layer = np.array([lname.index(str(p)[:-1]) for p in z["pop"]])
        else:                                                    # v117 file: layer from depth, all I cells "F"
            layer = np.searchsorted(LAYER_EDGES, y)              # 0..3 = L2/3, L4, L5, L6
            self.pop_of = np.array([pops.index(lname[l] + ("E" if e else "F")) for l, e in zip(layer, exc)])
        self.pops, self.condition, self.seed = pops, condition, seed
        self.area_of = np.zeros(N, int)
        self.group = self.pop_of.copy()                         # one area: group = population
        self.n_groups = len(pops)
        self.sign = np.where(exc, 1.0, -1.0)
        self.sizes = np.bincount(self.pop_of, minlength=len(pops))
        self.in_idx = np.nonzero(self.pop_of == pops.index("L4E"))[0]
        self.out_idx = np.nonzero(self.pop_of == pops.index("L5E"))[0]

        mask = np.zeros((N, N), bool)
        strength = np.zeros((N, N), np.float32)
        mask[post, pre] = True                                   # W[target, source]
        strength[post, pre] = size / size.mean()
        np.fill_diagonal(mask, False)
        cls = layer * 2 + (~exc).astype(int)                     # 8 classes for the measured table
        P8 = np.zeros((8, 8))
        for a in range(8):
            for b in range(8):
                ia, ib = cls == a, cls == b
                pairs = ia.sum() * ib.sum() - (ia & ib).sum()
                P8[a, b] = mask[np.ix_(ia, ib)].sum() / max(1, pairs)
        self.P8 = P8
        prob = P8[cls][:, cls]
        np.fill_diagonal(prob, 0.0)
        self.rewire_fraction, slots = 0.0, None
        if condition == "microns_rewire":
            mask, self.rewire_fraction, slots = _degree_preserving_rewire(mask, exc.astype(int), rng)
        elif condition == "microns_table":
            mask = rng.random((N, N)) < prob
            strength = np.ones((N, N), np.float32)
        self.mask = mask

        A = d["A"] / d["A"][np.ix_(d["exc"], d["exc"])].mean() * GAIN
        k_exp = np.maximum(1.0, prob.sum(1))
        amp = A[self.pop_of][:, self.pop_of]
        self.base = (amp / np.sqrt(k_exp)[:, None] * strength).astype(np.float32)
        self.alpha0 = np.clip(DT_MS / d["tau_m"][self.pop_of], 0.05, 1.0).astype(np.float32)
        G = self.n_groups
        self.label = (self.group[:, None] * G + self.group[None, :]).astype(np.int64)
        if condition == "microns_rewire":                       # moved connections keep label and strength
            tgt, src, (ot, os_) = slots
            lab, base = self.label.copy(), self.base.copy()
            lab[tgt, src] = self.group[ot] * G + self.group[os_]
            base[tgt, src] = self.base[ot, os_]
            self.label, self.base = lab, base

    def stats(self):
        return dict(condition=self.condition, seed=self.seed, units=int(self.N), synapses=int(self.mask.sum()),
                    density=round(float(self.mask.mean()), 4),
                    sizes=dict(zip(self.pops, map(int, self.sizes))),
                    rewired_edges_per_edge=round(self.rewire_fraction, 3), P8=np.round(self.P8, 4).tolist(),
                    n_in=int(len(self.in_idx)), n_out=int(len(self.out_idx)))
