"""Stage 119 VOCAB_GROW: a grown reader 0 reads known text bit-identically, reads new words with their rows, and
the saved file restores them (needs reader 0's weights at /home/claude/models; skipped otherwise)."""
import os, sys
import pytest

torch = pytest.importorskip("torch")
HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.join(HERE, "..", "scripts"); sys.path.insert(0, SC); sys.path.insert(0, os.path.join(HERE, ".."))
W = "/home/claude/models/day_night/year4_cycle/books/awake_s0.pt"
pytestmark = pytest.mark.skipif(not os.path.exists(W), reason="reader 0 weights not here")


def _grown(M, words=("album", "census", "politician"), names=("ravelstein",)):
    import grow_vocab as GV
    torch.manual_seed(0); G = GV.Grown(list(words), list(names), M.m.e.base.weight[3].detach())
    with torch.no_grad(): G.emb.weight.add_(torch.randn_like(G.emb.weight) * 3)        # rows far from <unk>: differences would show
    return G


def test_known_text_identical_new_words_differ(tmp_path):
    import grow_vocab as GV
    M = GV.load_reader(0); known = [["mary", "went", "to", "the", "kitchen"], ["where", "is", "the", "ball", "now"], ["the", "big", "dogs", "were", "happy"]]
    newer = [["the", "album", "was", "a", "big", "hit"], ["ravelstein", "saw", "the", "census"]]
    GV.register(M, [w for s in newer for w in s]); before_k = GV.read(M, GV.pad([GV.enc(M, s) for s in known]))[0]
    before_n = GV.read(M, GV.pad([GV.enc(M, s) for s in newer]))[0]
    step_k = M.m(GV.pad([GV.enc(M, s) for s in known]), torch.zeros(3, 3, 409), torch.zeros(3, 3))[0]
    G = GV.attach(M, _grown(M), verbose=False)
    after_k = GV.read(M, GV.pad([GV.enc(M, s) for s in known]))[0]; after_n = GV.read(M, GV.pad([GV.enc(M, s) for s in newer]))[0]
    assert torch.equal(before_k, after_k)                                                     # bit-identical, fused reading
    assert torch.equal(step_k, M.m(GV.pad([GV.enc(M, s) for s in known]), torch.zeros(3, 3, 409), torch.zeros(3, 3))[0])   # and step by step
    assert torch.equal(before_n[0, :2], after_n[0, :2])                                     # before the first new word ("<s> the"): unchanged
    assert not torch.allclose(before_n, after_n)                                             # new words: read with their rows
    p = str(tmp_path / "g.pt"); torch.save(G.state(), p)
    M2 = GV.load_reader(0); GV.attach(M2, p, verbose=False); GV.register(M2, [w for s in newer for w in s])
    assert torch.equal(after_n, GV.read(M2, GV.pad([GV.enc(M2, s) for s in newer]))[0])   # the file restores them


def test_strict_leaves_passage_words_unknown(tmp_path):
    import grow_vocab as GV
    M = GV.load_reader(0); G = _grown(M); z = G.state(); z["meta"] = dict(in_passages=["album"]); p = str(tmp_path / "g.pt"); torch.save(z, p)
    s = [["the", "album", "was", "a", "big", "hit"]]; GV.register(M, s[0]); ref = GV.read(M, GV.pad([GV.enc(M, x) for x in s]))[0]
    GV.attach(M, p, strict=True, verbose=False)
    assert torch.equal(ref, GV.read(M, GV.pad([GV.enc(M, x) for x in s]))[0])
