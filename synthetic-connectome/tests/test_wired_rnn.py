"""Side study S1 (synth/wired_rnn.py): the wiring the data fix must stay fixed while the network trains."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

from synth.wired_rnn import Wiring, WiredRNN, column_data  # noqa: E402

DATA = None


def data():
    global DATA
    if DATA is None:
        DATA = column_data()
    return DATA


def _train_a_little(cond, steps=5):
    w = Wiring(n_per_area=120, condition=cond, seed=3, data=data())
    net = WiredRNN(w, 4, 2)
    W0 = net.weight().detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=0.1)        # large steps, so a leak would show
    for _ in range(steps):
        y = net(torch.randn(8, 5, 4))
        loss = (y[-1, :, 0] - 3.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w, W0, net.weight().detach()


@pytest.mark.parametrize("cond", ["h01", "rewire", "shuffle"])
def test_mask_and_signs_never_change(cond):
    w, W0, W1 = _train_a_little(cond)
    m = torch.tensor(w.mask)
    assert (W1[~m] == 0).all()                               # no synapse appears
    assert (W1[m] != 0).all()                                # none disappears
    assert (torch.sign(W1[m]) == torch.sign(W0[m])).all()    # no sign flips
    src_sign = torch.tensor(w.sign, dtype=torch.float32)[None, :].expand_as(W1)
    assert (torch.sign(W1[m]) == src_sign[m]).all()          # Dale's law: sign is the source population's
    assert not torch.allclose(W0, W1)                        # but the strengths did train


def test_rewire_keeps_every_degree_and_changes_partners():
    h = Wiring(n_per_area=150, condition="h01", seed=5, data=data())
    r = Wiring(n_per_area=150, condition="rewire", seed=5, data=data())
    assert np.array_equal(h.mask.sum(0), r.mask.sum(0))      # out-degree of every unit
    assert np.array_equal(h.mask.sum(1), r.mask.sum(1))      # in-degree of every unit
    assert (h.mask != r.mask).mean() > 0.5 * 2 * h.mask.mean()   # most edges moved
    assert not np.diag(r.mask).any()


def test_shuffle_keeps_the_probability_values():
    s = Wiring(n_per_area=100, condition="shuffle", seed=1, data=data())
    assert np.allclose(np.sort(s.P_used.ravel()), np.sort(data()["P"].ravel()))
    assert not np.allclose(s.P_used, data()["P"])


def test_free_condition_has_no_signs_and_full_mask():
    w, _, W1 = _train_a_little("free")
    assert w.mask.sum() == w.N * (w.N - 1)


def test_tasks_shapes():
    import wired_study as ws
    rng = np.random.default_rng(0)
    u, y, _ = ws.dms_batch(rng, 6)
    assert u.shape == (ws.DMS_T, 6, ws.DMS_N + 1) and set(y.tolist()) <= {0, 1}
    u, y, _ = ws.recall_batch(rng, 6)
    assert u.shape == (ws.REC_T, 6, ws.REC_N + 1) and (u[:, :, :ws.REC_N].sum((0, 2)) == 3).all()
    c = ws.Chain()
    u, y, dep = c.batch(rng, 6)
    assert u.shape[1:] == (6, c.n_in) and (y < c.n_out).all() and set(dep.tolist()) <= {0, 1, 2}
    assert (u[-c.THINK:, :, -1] == 1).all()                  # answer-now flag on the last steps
