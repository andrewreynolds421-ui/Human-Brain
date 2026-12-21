"""A drop-in replacement for an nn.GRUCell built from the S1 wired rate cortex (step 4 of the S1 follow-up plan).

    cell = EICell(input_size, condition="h01", seed=0)      # cell.hidden_size is the number of rate units
    h = cell(x, h)                                          # same call as nn.GRUCell(x, h)

The state is the units' membrane variable; each call runs `micro` steps of
    x <- x + alpha * (-x + W r + b + U inp),   r = tanh(softplus(x))   (the bounded rates of S1 run 4)
with W from synth.wired_rnn (any condition: h01, rewire_matched, shuffle, free, dense_dale, dense_pathway), and returns
the new state. Input enters every unit through U (unlike S1, where only 46d L4E received it), because here the input
is the working memory's whole context. ASSUMED design choices: micro = 2 steps per call, input to all units.
Intended use: main VEGA's prefrontal working memory (hippo_events.py `s.pfc`), compared against its GRU.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .wired_rnn import Wiring, WiredRNN


class EICell(nn.Module):
    def __init__(self, input_size, condition="h01", seed=0, n_per_area=64, micro=2, data=None, size=None):
        """size: exact number of units wanted (e.g. VEGA's P = 256). The smallest wiring with at least `size` units is
        built and `size` of its units are kept at random (the rest are dropped from W, time constants and biases)."""
        super().__init__()
        if size is not None:
            n_per_area = 4
            while Wiring(n_per_area=n_per_area, condition=condition, seed=seed, data=data).N < size:
                n_per_area += 2
        w = Wiring(n_per_area=n_per_area, condition=condition, seed=seed, data=data)
        self.net = WiredRNN(w, n_in=1, n_out=1)          # only its weights, time constants and biases are used
        keep = torch.arange(w.N) if size is None else torch.sort(torch.randperm(
            w.N, generator=torch.Generator().manual_seed(seed))[:size]).values
        self.register_buffer("keep", keep)
        self.hidden_size, self.input_size, self.micro = len(keep), input_size, micro
        self.U = nn.Linear(input_size, len(keep))

    def forward(self, inp, h=None):
        c = self.net
        if h is None:
            h = torch.zeros(inp.shape[0], self.hidden_size, device=inp.device)
        k = self.keep
        W = c.weight()[k][:, k]
        alpha = torch.sigmoid(c.alpha_logit)[c.group][k]
        b = c.bias[c.group][k]
        u = self.U(inp)
        x = h
        for _ in range(self.micro):
            r = torch.tanh(F.softplus(x))
            x = x + alpha * (-x + r @ W.T + b + u)
        return x
