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


@pytest.mark.parametrize("cond", ["h01", "rewire", "rewire_matched", "shuffle"])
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


def test_matched_rewire_trains_exactly_the_h01_pathways():
    h = Wiring(n_per_area=150, condition="h01", seed=5, data=data())
    m = Wiring(n_per_area=150, condition="rewire_matched", seed=5, data=data())
    r = Wiring(n_per_area=150, condition="rewire", seed=5, data=data())
    assert np.array_equal(m.mask, r.mask)                    # same rewired synapses as 'rewire'
    hl = np.unique(h.label[h.mask], return_counts=True)
    ml = np.unique(m.label[m.mask], return_counts=True)
    assert np.array_equal(hl[0], ml[0]) and np.array_equal(hl[1], ml[1])   # same pathways, same synapse counts
    assert np.allclose(np.sort(h.base[h.mask]), np.sort(m.base[m.mask]))   # same starting strengths
    assert len(np.unique(r.label[r.mask])) > len(hl[0])      # the unmatched rewire uses more pathways


def test_chain2_stories_have_distinct_places_and_a_curriculum():
    import wired_study as ws
    import make_chain_task as mct
    rng = np.random.default_rng(0)
    for d in (0, 1, 2):
        lines, q, a, _ = ws.story_v2(mct, rng, d)
        ends = [l.rstrip(".").split()[-1] for l in lines if l.rstrip(".").split()[-1] in mct.PLACE]
        assert len(ends) == 4 and len(set(ends)) == 4 and a in ends
    spec = ws.task_spec("chain2")
    spec["chain"].stage = 0
    _, _, dep = spec["batch"](rng, 32)
    assert set(dep.tolist()) == {0}


def test_ei_cell_like_gru():
    """EICell takes and returns states like nn.GRUCell, and learns (its pathway scales change)."""
    from synth.ei_cell import EICell
    cell = EICell(10, condition="h01", seed=0)
    x = torch.randn(4, 10)
    h = cell(x)
    assert h.shape == (4, cell.hidden_size)
    h2 = cell(x, h)
    h2.pow(2).mean().backward()
    assert cell.net.g.grad is not None and cell.net.g.grad.abs().sum() > 0


def test_dense_controls():
    """dense_dale keeps each source unit's sign; dense_pathway is fully connected with Dale signs."""
    from synth.wired_rnn import Wiring, WiredRNN
    for cond in ("dense_dale", "dense_pathway"):
        w = Wiring(n_per_area=40, condition=cond, seed=0)
        net = WiredRNN(w, 3, 2)
        W = net.weight().detach()
        assert w.mask.mean() > 0.95
        sign = torch.tensor(w.sign, dtype=torch.float32)
        assert ((W * sign[None, :]) >= 0).all()


def test_microns_human_column():
    import numpy as np
    from synth.microns_wiring import MicronsWiring, HUMAN_I_FACTOR, HUMAN_II_NETWORK
    m, h = MicronsWiring("microns"), MicronsWiring("microns_human", seed=1)
    em, im, eh, ih = m.sign > 0, m.sign < 0, h.sign > 0, h.sign < 0
    assert abs(ih.sum() / im.sum() - HUMAN_I_FACTOR) < 0.01
    assert abs(h.mask[np.ix_(ih, ih)].sum() / m.mask[np.ix_(im, im)].sum() - HUMAN_II_NETWORK) < 0.01
    # inhibitory inputs per pyramidal cell about unchanged
    assert abs(h.mask[np.ix_(eh, ih)].sum(1).mean() / m.mask[np.ix_(em, im)].sum(1).mean() - 1) < 0.05
