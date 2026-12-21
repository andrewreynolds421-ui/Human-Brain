"""Stage 136: VEGA's ears speak the reader's language.

The belt of the ears (Stage 135) is given a new last layer that ends in the reader's own word vector (the 128 numbers
VEGA's language cortex gets when it reads a word), so a heard word reaches the reader the same way a read word does
(MODEL: in the brain, heard and read words meet in shared lexical-semantic areas of the temporal lobe, e.g. Marinkovic
et al. 2003, Deniz et al. 2019 - the same meaning maps for listening and reading).

Training: the heard word's vector is pulled toward the reader's vector for that word and away from other words'
(softmax over cosine similarity to the reader vectors of every word heard in training). The reader is never changed.

Tests (12 held-out stories, storytellers never heard):
  recognise     nearest reader word among (a) the 1,109 Stage 135 words, (b) every word VEGA can read (26,869)
  unheard       words VEGA can read but never heard in training: rank of the right word among all readable words
  listen        the reader reads the story from heard vectors instead of text: next-word loss, and how close its
                state is to the state it has when reading the text
  brain         reader states from heard speech, fitted to the listener's cortex (as brain-compare)

    python ears_reader.py train  --seed 0
    python ears_reader.py test   --seed 0
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P)); sys.path.insert(0, str(P.parent))
import ears as E

VEGA = os.environ.get("VEGA", "/home/claude/vega")
sys.path.insert(0, f"{VEGA}/code")
os.environ.setdefault("VOCAB", f"{VEGA}/reader_vocab_s0.txt"); os.environ.setdefault("READER_PT", f"{VEGA}/reader_s0.pt")
import grow_vocab as GV

MIN_HEARD = int(os.environ.get("MIN_HEARD", 2))           # a word is a training target if heard this often


def reader():
    M = GV.load_reader(0); GV.attach(M, f"{VEGA}/grown_vocab_s0.pt", verbose=False)
    return M


def tok(M, w):
    """the reader's id for a heard word ('anna's' -> 'anna'), or None if VEGA cannot read it (unknown or a bare name)"""
    w = w.replace("’", "'").strip("'")
    if w.endswith("'s") and w[:-2]:
        w = w[:-2]
    i = M.stoi.get(w)
    if i is None:
        return None
    if i < M.V:
        return i if i > 3 else None
    g = int(M.grown.lut[i]) if i < len(M.grown.lut) else -1
    return i if g >= 1 else None


def readable(M):
    ids = [i for i in range(4, M.V)] + [i for i in range(M.V, len(M.itos)) if i < len(M.grown.lut) and int(M.grown.lut[i]) >= 1]
    return torch.tensor(ids)


def word_vectors(M, ids):
    with torch.no_grad():
        return M.m.e(ids[None])[0]


class Hear2Read(torch.nn.Module):
    def __init__(s, belt):
        super().__init__()
        s.belt = belt; s.head = torch.nn.Linear(256, 128); s.scale = torch.nn.Parameter(torch.tensor(10.0))

    def forward(s, x, m):
        return s.head(s.belt.embed(x, m))


def cos_logits(h, T, scale):
    return scale * torch.nn.functional.normalize(h, dim=1) @ torch.nn.functional.normalize(T, dim=1).T


def setup(seed):
    M = reader()
    data, vocab, ix, cnt = E.word_sets(seed, "full")
    a1n, mu, sd = E.load_a1(torch, seed, "full")
    ck = torch.load(E.DATA / "models" / f"belt_full_s{seed}.pt", weights_only=False)
    belt = E.belt_net(torch, E.N_A1, len(ck["vocab"])); belt.load_state_dict(ck["state"])
    return M, data, vocab, cnt, a1n, mu, sd, belt


def train(seed, epochs=int(os.environ.get("EPOCHS", 10))):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    M, data, vocab, cnt, a1n, mu, sd, belt = setup(seed)
    heard = {}
    for st, a, b, w in data["train"]:
        i = tok(M, w)
        if i is not None:
            heard[i] = heard.get(i, 0) + 1
    tgt_ids = torch.tensor(sorted(i for i, n in heard.items() if n >= MIN_HEARD)); pos = {int(i): k for k, i in enumerate(tgt_ids)}
    T = word_vectors(M, tgt_ids)
    tr = [(st, a, b, w, pos[tok(M, w)]) for st, a, b, w in data["train"] if tok(M, w) is not None and tok(M, w) in pos]
    C = E.load_coch({st for part in data.values() for st, *_ in part})
    net = Hear2Read(belt); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    nb = len(tr) // 64; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * nb)
    print(f"targets: {len(tgt_ids)} readable words heard >= {MIN_HEARD}x; {len(tr)} training tokens", flush=True)
    t0 = time.time(); hist = []
    for ep in range(epochs):
        net.train(); order = np.random.permutation(len(tr)); tot = 0
        for k in range(nb):
            part = [tr[i] for i in order[k * 64:(k + 1) * 64]]
            x, m, _ = E.batch([p[:4] for p in part], C, mu, sd, {}, torch)
            y = torch.tensor([p[4] for p in part])
            loss = torch.nn.functional.cross_entropy(cos_logits(net(a1n(x)[..., :x.shape[-1]], m), T, net.scale), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        hist.append({"epoch": ep + 1, "loss": tot / nb, "min": round((time.time() - t0) / 60, 1)}); print(hist[-1], flush=True)
    torch.save({"state": net.state_dict(), "targets": tgt_ids, "hist": hist}, E.DATA / "models" / f"hear2read_s{seed}.pt")


def heard_vectors(net, a1n, items, C, mu, sd):
    out = []
    net.eval()
    with torch.no_grad():
        for k in range(0, len(items), 256):
            x, m, _ = E.batch(items[k:k + 256], C, mu, sd, {}, torch)
            out.append(net(a1n(x)[..., :x.shape[-1]], m))
    return torch.cat(out) if out else torch.zeros(0, 128)


def read_vectors(M, e):
    """the reader (fused GRU, as GV.read) on given word vectors e (B, T, 128), BOS vector first"""
    m = M.m; B, T, _ = e.shape
    nl = m.null.reshape(1, 1, -1); r = nl.expand(B, T, -1).clone(); r[:, 0] = 0
    h, _ = GV.fused(M)(torch.cat([e, r], -1))
    return torch.cat([h, nl.expand(B, T, -1)], -1)


def test(seed):
    torch.manual_seed(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    M, data, vocab, cnt, a1n, mu, sd, belt = setup(seed)
    ck = torch.load(E.DATA / "models" / f"hear2read_s{seed}.pt", weights_only=False)
    net = Hear2Read(belt); net.load_state_dict(ck["state"]); tgt = set(int(i) for i in ck["targets"])
    C = E.load_coch({st for st, *_ in data["test"]})
    allr = readable(M); Tall = word_vectors(M, allr); col = {int(i): k for k, i in enumerate(allr)}
    v_ids = torch.tensor([tok(M, w) for w in vocab if tok(M, w) is not None]); Tv = word_vectors(M, v_ids)
    colv = {int(i): k for k, i in enumerate(v_ids)}
    items = [x for x in data["test"]]; ids = [tok(M, w) for *_, w in items]
    H = heard_vectors(net, a1n, items, C, mu, sd)
    res = {"config": {"seed": seed, "readable_words": len(allr), "targets": len(tgt), "test_tokens": len(items)}}
    # recognise
    ok = [k for k, i in enumerate(ids) if i is not None]
    Lall = cos_logits(H[ok], Tall, 1.0); rank_all = []
    for r, k in enumerate(ok):
        rank_all.append(int((Lall[r] > Lall[r, col[ids[k]]]).sum()))
    rank_all = np.array(rank_all); heardw = np.array([ids[k] in tgt for k in ok])
    inv = np.array([ids[k] in colv for k in ok])
    Lv = cos_logits(H[[ok[j] for j in np.where(inv)[0]]], Tv, 1.0)
    top1_v = float(np.mean([int(Lv[r].argmax()) == colv[ids[ok[j]]] for r, j in enumerate(np.where(inv)[0])]))
    res["recognise"] = {"top1_among_1109_stage135_words": top1_v,
                        "top1_among_all_readable": float((rank_all[heardw] == 0).mean()),
                        "top10_among_all_readable": float((rank_all[heardw] < 10).mean()),
                        "tokens_heard_words": int(heardw.sum())}
    res["unheard"] = {"tokens": int((~heardw).sum()), "words": len({ids[k] for k in np.array(ok)[~heardw]}),
                      "median_rank_of_right_word": float(np.median(rank_all[~heardw])) if (~heardw).any() else None,
                      "top10": float((rank_all[~heardw] < 10).mean()) if (~heardw).any() else None,
                      "chance_median_rank": len(allr) / 2}
    # listen: each test story read from text, from heard vectors, from heard vectors snapped to the nearest word
    lis = {"text": [], "heard": [], "heard_snapped": [], "heard_soft": [], "nothing_heard": [], "cos_state_heard_vs_text": []}
    for st in E.TEST:
        ks = [k for k, (s, *_) in enumerate(items) if s == st and ids[k] is not None]
        if len(ks) < 50:
            continue
        x = torch.tensor([1] + [ids[k] for k in ks])[None]
        with torch.no_grad():
            et = M.m.e(x); eh = et.clone(); eh[0, 1:] = H[ks]
            Ls = cos_logits(H[ks], Tall, 1.0).argmax(1); es = et.clone(); es[0, 1:] = Tall[Ls]
            pr = torch.softmax(cos_logits(H[ks], Tall, float(net.scale)), 1); ef = et.clone(); ef[0, 1:] = pr @ Tall   # the expected word vector
            eu = et.clone(); eu[0, 1:] = M.m.e(torch.tensor([[3]]))[0, 0]                      # every word <unk>
            nxt = x[0, 1:]; known = nxt < M.V
            for name, e in (("text", et), ("heard", eh), ("heard_snapped", es), ("heard_soft", ef), ("nothing_heard", eu)):
                o = read_vectors(M, e)[0, :-1]
                lp = M.m.o.log_prob(o[known])[torch.arange(int(known.sum())), nxt[known]]
                lis[name].append(float(-lp.mean()))
                if name == "heard":
                    ot = read_vectors(M, et)[0, :, :256]; oh = read_vectors(M, eh)[0, :, :256]
                    lis["cos_state_heard_vs_text"].append(float(torch.nn.functional.cosine_similarity(ot, oh, dim=1).mean()))
    res["listen"] = {k: float(np.mean(v)) for k, v in lis.items()} | {"stories": len(lis["text"]),
                     "note": "next-word loss in nats per word (known words); lower = reader predicts better"}
    E.RES.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(E.RES / f"hear2read_s{seed}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def brain(seed, W=20):
    """reader state after the last W words (as brain-compare's ctx20), from text and from heard speech, at fMRI times"""
    import ears_brain as EB
    torch.manual_seed(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    M, data, vocab, cnt, a1n, mu, sd, belt = setup(seed)
    ck = torch.load(E.DATA / "models" / f"hear2read_s{seed}.pt", weights_only=False)
    net = Hear2Read(belt); net.load_state_dict(ck["state"])
    out = {"h2r_text": {}, "h2r_heard": {}}
    for st in EB.stories:
        C = E.load_coch([st])
        w = E.words_of(st)
        items = [(st, int(a * 100) - E.PAD, min(int(b * 100) + E.PAD, int(a * 100) - E.PAD + E.MAXF), ww) for a, b, ww in w]
        ids = torch.tensor([tok(M, ww) or 3 for *_, ww in items])
        H = heard_vectors(net, a1n, items, C, mu, sd)
        with torch.no_grad():
            et = M.m.e(ids[None])[0]
            bos = M.m.e(torch.tensor([[1]]))[0, 0]
            for name, ev in (("h2r_text", et), ("h2r_heard", H)):
                seqs = torch.stack([torch.cat([bos[None], torch.cat([ev.new_zeros(max(0, W - 1 - i), 128), ev[max(0, i - W + 1):i + 1]])]) for i in range(len(ids))])
                # zero vectors stand in for 'no word yet' at the start of a story (pads the window on the left)
                o = torch.cat([read_vectors(M, seqs[k:k + 512])[:, -1, :256] for k in range(0, len(seqs), 512)])
                wt = np.array([(a + b) / 2 for a, b, _ in w])
                out[name][st] = EB.lanczos(o.numpy(), wt, EB.timing(st)).astype(np.float32)
        print(st, flush=True)
    for k, d in out.items():
        np.savez(EB.OUT / f"{k}.npz", **d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    {"train": train, "test": test, "brain": brain}[a.cmd](a.seed)


# ---------------------------------------------------------------- Stage 137b: top-down help from the reader
def decode(M, H, utt_lens, scale, lam, allr, T, K=50):
    """Pick each heard word with the reader's expectation: score = log p_ears(word) + lam * log p_reader(word | the words
    picked so far in this utterance). MODEL: top-down prediction in speech perception - listeners hear a word more easily
    when context predicts it (Miller, Heise & Lichten 1951; predictive coding accounts, e.g. Sohoglu et al. 2012).
    lam = 0 is the ears alone. Returns readable-word indices into allr."""
    g = GV.fused(M); m = M.m; null = m.null.reshape(1, 1, -1)
    lpe = torch.log_softmax(cos_logits(H, T, scale), 1)
    top = lpe.topk(K, 1); ids_all = allr
    out = []; k = 0
    bos = m.e(torch.tensor([[1]]))
    with torch.no_grad():
        for n in utt_lens:
            h = None; x = torch.cat([bos, torch.zeros_like(null)], -1)
            for t in range(n):
                o, h = g(x, h)
                lr = m.o.log_prob(torch.cat([o[:, -1], null[:, 0]], -1))[0]              # over the reader's own words
                cand = ids_all[top.indices[k]]
                rl = torch.where(cand < M.V, lr[cand.clamp(max=M.V - 1)], lr[3])         # grown words: as <unk>
                best = int(top.indices[k][int((top.values[k] + lam * rl).argmax())])
                out.append(best)
                x = torch.cat([m.e(ids_all[best].reshape(1, 1)), null], -1); k += 1
    return out
