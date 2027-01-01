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
