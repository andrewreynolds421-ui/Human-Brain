"""Stage 132 nights (scripts/night.py): known text reads bit-identically after a NIGHT=words night; checkpoints and the
saved reader bring back exactly the reader the nights made. Needs the VEGA bundle's reader (skipped without it)."""
import os, sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(SC, "scripts")); sys.path.insert(0, SC)
READER = "/home/claude/models/day_night/year4_cycle/books/awake_s0.pt"
GROWN = os.environ.get("BIG_VOCAB", os.path.join(SC, "..", "runs", "v119_grow_vocab_s0", "grown_vocab_s0.pt"))
pytestmark = pytest.mark.skipif(not (os.path.exists(READER) and os.path.exists(GROWN)), reason="needs the VEGA bundle reader and the grown vocabulary")


def reader():
    import grow_vocab as GV
    M = GV.load_reader(0); GV.attach(M, GROWN, verbose=False); return M


def day(seed=0):
    rng = np.random.default_rng(seed); made = ["zorblat", "quenvik", "drumeloo"]            # made-up words met several times
    base = [["the", "cat", "sat", "on", "the", "mat"], ["a", "dog", "ran", "to", "the", "house"], ["she", "saw", "the", "big", "tree"]]
    its = []
    for k in range(60):
        s = [list(base[k % 3]) for _ in range(3)]; s[1][1] = made[k % 3]; its.append(dict(sents=s))
    return its, rng.random(60) < 0.5


def known(M):
    import night as NG
    N = NG.Night.__new__(NG.Night); N.M = M; N.G = M.grown
    x = __import__("grow_vocab").pad([N._ids(s) for s in (["the", "cat", "sat", "on", "the", "mat"], ["where", "is", "the", "milk"])])
    import torch
    with torch.no_grad(): return N._read(x, N._gru(False)).clone()


def test_words_night_keeps_known_text_and_round_trips(tmp_path, monkeypatch):
    import night as NG, torch
    monkeypatch.setenv("NIGHT_SENTS", "400"); monkeypatch.setenv("NIGHT_BOOK_SENTS", "500"); monkeypatch.setenv("NIGHT_MAX_BOOKS", "3"); monkeypatch.setenv("NIGHT_NHELD", "50")
    M = reader(); before = known(M)
    its, right = day()
    N = NG.Night(M, "words", held_pages=its[:5])
    N.saw(its, right); rec = N.sleep(100)
    assert rec["new_words"] >= 3 and rec["rows_taught"] > 0
    assert torch.equal(known(M), before)                                                   # known words: bit-identical
    st = N.state(); NG.save_reader(M, str(tmp_path / "r.pt"))
    emb = M.grown.emb.weight.detach().clone()
    with torch.no_grad(): M.grown.emb.weight.add_(1.0)
    N.load(st); assert torch.equal(M.grown.emb.weight, emb)
    M2 = reader(); NG.load_reader(M2, str(tmp_path / "r.pt"))
    w = "zorblat"; assert int(M2.grown.lut[M2.stoi[w]]) == int(M.grown.lut[M.stoi[w]]) > 0
    assert torch.equal(M2.grown.emb.weight, M.grown.emb.weight)
