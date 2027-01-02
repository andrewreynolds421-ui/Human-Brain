import numpy as np
import pytest

pytest.importorskip("numba")
from synth.organoid import Culture


def test_rewiring_keeps_learned_weights():
    c = Culture(0, n=200, diameter=600)
    c.w[:] = np.arange(1, c.w.size + 1) / c.w.size
    old = dict(zip(zip(c.pre, c.post), c.w))
    c.radius += 20
    c.wire()
    new = dict(zip(zip(c.pre, c.post), c.w))
    assert len(new) > len(old) and all(new[k] == v for k, v in old.items())


def test_pulse_fires_cells_near_the_electrode():
    c = Culture(0, n=200, diameter=600)
    t, i = c.run(20, [(5, 500)] * 5, plastic=False)
    near = set(c.el_cell[c.el_ptr[500]:c.el_ptr[501]])
    assert near & set(i[t == 5])


def test_pre_before_post_strengthens_and_reverse_weakens():
    for order, sign in ((1, 1), (-1, -1)):
        c = Culture(0, n=200, diameter=600, noise=0.0, drive_mu=0.0, drive_sd=0.0)
        k = np.flatnonzero(c.ee)[0]
        c.w[:] = 0.0
        c.w[k] = c.w_e / 10
        a, b = c.pre[k], c.post[k]
        c.el_ptr, c.el_cell, c.el_p = np.array([0, 1, 2]), np.array([a, b]), np.ones(2)
        first, second = (0, 1) if order == 1 else (1, 0)
        c.run(40, [(5, first), (15, second)])
        assert np.sign(c.w[k] - c.w_e / 10) == sign


def test_dopamine_gates_learning():
    for da, sign in ((1, 1), (-1, -1), (0, 0)):
        c = Culture(0, n=200, diameter=600, noise=0.0, drive_mu=0.0, drive_sd=0.0)
        j = np.bincount(c.post[c.ee], minlength=c.n).argmax()
        k, other = np.flatnonzero(c.ee & (c.post == j))[:2]
        c.w[:] = 0.0
        c.w[[k, other]] = c.w_e / 10
        c.el_ptr, c.el_cell, c.el_p = np.array([0, 1, 2]), np.array([c.pre[k], c.post[k]]), np.ones(2)
        before = c.w.copy()
        c.run(40, [(5, 0), (15, 1)], "dopamine")
        assert np.array_equal(c.w, before)              # a pairing alone changes nothing
        c.dopamine(da, 0.1)
        assert np.sign(round(c.w[k] - before[k], 9)) == sign
        assert np.isclose(c.w.sum(), before.sum())      # the cell's total input is held


def test_turnover_keeps_each_cells_input_count_and_spares_strong_links():
    c = Culture(0, n=200, diameter=600)
    c.radius[:] = 100
    c.wire()
    count = np.bincount(c.post[c.ee], minlength=c.n)
    strong = {(i, j): w for i, j, w in zip(c.pre, c.post, c.w) if w >= 0.5 * c.w_e}
    other = ~c.ee
    inhibitory = sorted(zip(c.pre[other], c.post[other], c.w[other]))
    n = c.turnover(np.random.default_rng(0), weak=0.5)
    after = dict(zip(zip(c.pre, c.post), c.w))
    assert n > 0 and np.array_equal(count, np.bincount(c.post[c.ee], minlength=c.n))
    assert len(after) == len(c.w)                                   # no doubled links
    assert all(after[k] == w for k, w in strong.items())
    assert inhibitory == sorted(zip(c.pre[~c.ee], c.post[~c.ee], c.w[~c.ee]))
    assert np.array_equal(np.repeat(np.arange(c.n), np.diff(c.out_ptr)), c.pre)
    c.run(50)


def test_signed_tags_cancel_the_reverse_order():
    for order, sign in (((5, 15), 1), ((15, 5), -1)):
        c = Culture(0, n=200, diameter=600, noise=0.0, drive_mu=0.0, drive_sd=0.0)
        c.tag_minus = 1.0
        k = np.flatnonzero(c.ee)[0]
        c.w[:] = 0.0
        c.w[k] = c.w_e / 10
        c.el_ptr, c.el_cell, c.el_p = np.array([0, 1, 2]), np.array([c.pre[k], c.post[k]]), np.ones(2)
        c.run(40, [(order[0], 0), (order[1], 1)], "dopamine")
        assert np.sign(c.elig[k]) == sign
