#!/usr/bin/env python3
"""Stage 134 (side study): the reader learns to read whole passages, not one sentence at a time.

WHY. Reader 0 (Stage 73, the language cortex) learned next-word prediction one sentence at a time: every sentence started
from a blank state. Compared with real brains listening to stories (brain-compare/, 17 Dec 2026), its match with the
cortex got WORSE the more words back it read (1 word back r = 0.348, 50 words back 0.322, two listeners), while people
build meaning over whole paragraphs (Lerner et al. 2011; Jain & Huth 2018). Charter rule: train before altering the
design. So the same network, unchanged in shape, is taught on longer text.

WHAT. Passages of consecutive sentences from the books reader 0 grew up on (Project Gutenberg, never the test /
validation books), PASS_MIN..PASS_MAX words (ASSUMED 60..250), read as ONE stream: <s> sentence </s> <s> sentence </s>
... with the state carried across sentence ends (NO_MARKS=1: one unbroken stream of words, as speech is heard). Half of every step's text is single sentences read as before
(MIX_SINGLE, ASSUMED 0.5), so sentence reading - what VEGA's memory networks are built on - is kept, not overwritten
(Stages 69-71: replay old with new). Trained: the GRU and the output layer (LR, ASSUMED 3e-4). Frozen: the word table
and grown words, so every word still means what it meant.

MEASURES (held-out books, never trained on):
  context gain   next-word loss of sentences 2+ of a passage read ALONE minus read IN the passage (nats per word).
                 > 0 = the reader uses earlier sentences. The question this stage asks.
  by distance    the same loss with 0, 1, 2, 4 earlier sentences of context.
  sentences      loss on held-out single sentences (does sentence reading get worse? guard: > 0.05 nats is a fail).
Then brain-compare/ is run on the new reader (outside this script).

    python scripts/long_reader.py --minutes 300 --out runs/r134_long_reader       # one GitHub-sized job
Writes long_reader_s0.pt (drop-in for READER_PT: same keys as reader 0) and long_reader_s0.json (numbers only).
Text: Project Gutenberg (public domain). No text is saved.
"""
import argparse, json, os, random, re, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import grow_vocab as GV, grammar as GR  # noqa: E402

F = torch.nn.functional
E = os.environ.get


def book_passages(text):
    """the book's sentences in reading order, as lists of words (reader 0's own split: grammar.sentences), Sentences of 3..40 words (reader 0 saw 3..25)."""
    text = re.sub(r"\[[^\]]*\]", " ", text).replace("\r", "")
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if len(para) < 10 or para.isupper(): continue
        for s in re.split(r"(?<=[.!?])\s+", para):
            t = re.findall(r"[a-z]+(?:'[a-z]+)?", s.lower())
            if 3 <= len(t) <= 40: out.append(t)
    return out


def windows(sents, lo, hi, rng):
    """cut a book's sentence list into passages of lo..hi words (consecutive sentences)"""
    i, out = 0, []
    while i < len(sents):
        target = rng.integers(lo, hi + 1); j, n = i, 0
        while j < len(sents) and n + len(sents[j]) <= target: n += len(sents[j]); j += 1
        if j == i: j = i + 1
        if j - i >= 2: out.append(sents[i:j])
        i = j
    return out


class Trainer:
    def __init__(s, a):
        s.a = a; torch.manual_seed(a.seed); s.rng = np.random.default_rng(1340 + a.seed)
        s.M = M = GV.load_reader(a.seed)
        if a.big_vocab: GV.attach(M, a.big_vocab, verbose=False)
        m = M.m; m.eval()
        s.g = torch.nn.GRU(m.cell.input_size, m.cell.hidden_size, batch_first=True)
        with torch.no_grad():
            s.g.weight_ih_l0.copy_(m.cell.weight_ih); s.g.weight_hh_l0.copy_(m.cell.weight_hh)
            s.g.bias_ih_l0.copy_(m.cell.bias_ih); s.g.bias_hh_l0.copy_(m.cell.bias_hh)
        s.o = m.o
        if a.init:                                                                       # continue from an earlier Stage 134 reader
            z = {k: v for k, v in torch.load(a.init).items() if k.startswith(("cell.", "o."))}
            with torch.no_grad():
                s.g.weight_ih_l0.copy_(z["cell.weight_ih"]); s.g.weight_hh_l0.copy_(z["cell.weight_hh"]); s.g.bias_ih_l0.copy_(z["cell.bias_ih"]); s.g.bias_hh_l0.copy_(z["cell.bias_hh"])
                m.cell.load_state_dict({k[5:]: v for k, v in z.items() if k.startswith("cell.")})
            s.o.load_state_dict({k[2:]: v for k, v in z.items() if k.startswith("o.")}); print("init from", a.init, flush=True)
        for p in m.parameters(): p.requires_grad_(False)
        s.params = list(s.g.parameters()) + list(s.o.parameters())
        for p in s.params: p.requires_grad_(True)
        s.opt = torch.optim.Adam(s.params, lr=a.lr)
        s.step = 0; s.log = dict(stage="134 long reader", args=vars(a), checks=[])

    # ---------------------------------------------------------------------------------------------------------------- data
    def load(s):
        t0 = time.time(); books = []
        for text in GV.book_texts(s.a.max_books):
            b = book_passages(text)
            if len(b) > 50: books.append(b)
        idx = np.random.default_rng(0).permutation(len(books)); nh = max(3, len(books) // 25)      # ~4 % of books held out (fixed)
        held = [books[i] for i in idx[:nh]]; train = [books[i] for i in idx[nh:]]
        s.wiki_books, s.held_wiki = [], []
        if s.a.wiki_words:                                                               # Simple English Wikipedia: never its test pages
            import zlib
            GV.URL = E("WIKI_URL", GV.URL); path = GV.download(E("WIKI_DUMP", "/tmp/simplewiki.xml.bz2")); n_w = 0; tp = int(E("WIKI_TEST_PCT", 5))
            for n, text in enumerate(GV.wiki_articles(path)):
                doc = [[sys.intern(w) for w in t] for t, _ in GV.split_sents(text, True) if 3 <= len(t) <= 40]
                if len(doc) < 3: continue
                if zlib.crc32(f"wiki{n}".encode()) % 100 < tp:                             # wiki_qa's own test split
                    if len(s.held_wiki) < 400: s.held_wiki.append(doc)
                    continue
                s.wiki_books.append(doc); n_w += sum(map(len, doc))
                if n_w >= s.a.wiki_words and len(s.held_wiki) >= 100: break
        allw = [w for b in books + s.wiki_books + s.held_wiki for x in b for w in x]; GV.register(s.M, allw)
        s.train_sents = [x for b in train for x in b]; s.wiki_sents = [x for b in s.wiki_books for x in b]
        s.train_books = train
        hr = np.random.default_rng(7)
        s.held_pass = [p for b in held for p in windows(b, 120, 250, hr)]
        s.held_pass = [s.held_pass[i] for i in hr.permutation(len(s.held_pass))[:s.a.n_held]]
        hs = [x for b in held for x in b if len(x) <= 25]; s.held_sents = [hs[i] for i in hr.permutation(len(hs))[:2000]]
        s.held_wpass = [p for b in s.held_wiki for p in windows(b, 120, 250, hr)][:s.a.n_held]
        s.log["data"] = dict(books=len(books), held_books=nh, train_sentences=len(s.train_sents), train_words=sum(map(len, s.train_sents)),
                             held_passages=len(s.held_pass), held_sentences=len(s.held_sents),
                             wiki_docs=len(s.wiki_books), wiki_words=sum(len(x) for b in s.wiki_books for x in b), held_wiki_passages=len(s.held_wpass), secs=round(time.time() - t0))
        print("data:", s.log["data"], flush=True)

    def enc(s, words): return [1] + [s.M.stoi[w] for w in words] + [2]

    def tgt(s, y): return torch.where(y >= s.M.V, torch.full_like(y, 3), y)

    # ---------------------------------------------------------------------------------------------------------------- model
    def run(s, x):
        """reader outputs (B, T, 320) for ids x (B, T), BOS first - exactly grow_vocab.read, with the trainable GRU"""
        m = s.M.m; B, T = x.shape; e = m.e(x); nl = m.null.reshape(1, 1, -1)
        r = nl.expand(B, T, -1).clone(); r[:, 0] = 0
        h, _ = s.g(torch.cat([e, r], -1))
        return torch.cat([h, nl.expand(B, T, -1)], -1)

    def loss_on(s, seqs, mask=None):
        """mean next-token loss; seqs = lists of ids; mask[k][t] = 1 to score the prediction OF token t+1"""
        x = GV.pad(seqs); o = s.run(x[:, :-1]); y = s.tgt(x[:, 1:])
        keep = y > 0
        if mask is not None: keep = keep & GV.pad([mk[1:] for mk in mask]).bool()
        k = keep.reshape(-1)
        out = s.o(o.reshape(-1, o.shape[-1])[k], y.reshape(-1)[k])
        return out.loss, int(k.sum()), out.output

    def train_batch(s):
        wiki = bool(s.wiki_books) and s.rng.random() < s.a.wiki_share                    # this step reads Wikipedia, else the books
        if s.rng.random() < s.a.mix_single:
            pool = s.wiki_sents if wiki else s.train_sents
            seqs = [s.enc(pool[i]) for i in s.rng.integers(0, len(pool), s.a.bs_single)]
        else:
            seqs = []; docs = s.wiki_books if wiki else s.train_books
            for _ in range(s.a.bs_pass):
                b = docs[s.rng.integers(len(docs))]; target = s.rng.integers(s.a.pass_min, s.a.pass_max + 1)
                i = s.rng.integers(0, max(1, len(b) - 2)); ids, n = [], 0
                while i < len(b) and n + len(b[i]) <= target: ids += s.enc(b[i]); n += len(b[i]); i += 1
                if not ids: ids = s.enc(b[i - 1] if i else b[0])
                if s.a.no_marks: ids = [1] + [t for t in ids if t not in (1, 2)] + [2]   # one unbroken stream, as speech is heard
                seqs.append(ids)
        s.g.train(); loss, n, _ = s.loss_on(seqs)
        s.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(s.params, 1.0); s.opt.step(); s.step += 1
        return float(loss)

    # ---------------------------------------------------------------------------------------------------------------- checks
    @torch.no_grad()
    def check(s):
        s.g.eval(); res = {}
        # single sentences
        tot, n = 0.0, 0
        for k in range(0, len(s.held_sents), 256):
            l, c, _ = s.loss_on([s.enc(x) for x in s.held_sents[k:k + 256]]); tot += float(l) * c; n += c
        res["sentences"] = tot / n
        # passages: score sentences 2+ with 0, 1, 2, 4 or all earlier sentences in view
        for pre_, P in (("", s.held_pass), ("wiki_", s.held_wpass)):
          if not P: continue
          for ctx in (0, 1, 2, 4, 99):
            tot, n, seqs, masks = 0.0, 0, [], []
            for p in P:
                for j in range(1, len(p)):
                    pre = []
                    for x in p[max(0, j - ctx):j]: pre += s.enc(x)
                    cur = s.enc(p[j]); seq = pre + cur
                    mk = [0] * len(pre) + [0] + [1] * (len(cur) - 1)          # the words and </s> of sentence j
                    seqs.append(seq); masks.append(mk)
            order = np.argsort([len(q) for q in seqs])
            for k in range(0, len(order), 128):
                g = order[k:k + 128]
                l, c, _ = s.loss_on([seqs[i] for i in g], [masks[i] for i in g]); tot += float(l) * c; n += c
            res[f"{pre_}ctx{ctx}"] = tot / n
          res[f"{pre_}context_gain"] = res[f"{pre_}ctx0"] - res[f"{pre_}ctx99"]
        return res

    # ---------------------------------------------------------------------------------------------------------------- save
    def state_dict(s):
        sd = {k: v.clone() for k, v in s.M.m.state_dict().items()}
        sd["cell.weight_ih"] = s.g.weight_ih_l0.detach().clone(); sd["cell.weight_hh"] = s.g.weight_hh_l0.detach().clone()
        sd["cell.bias_ih"] = s.g.bias_ih_l0.detach().clone(); sd["cell.bias_hh"] = s.g.bias_hh_l0.detach().clone()
        return sd

    def save(s, final=False):
        os.makedirs(s.a.out, exist_ok=True); tag = f"long_reader_s{s.a.seed}"
        torch.save(s.state_dict(), os.path.join(s.a.out, tag + ".pt"))
        torch.save(dict(g=s.g.state_dict(), o=s.o.state_dict(), opt=s.opt.state_dict(), step=s.step, log=s.log), os.path.join(s.a.out, tag + ".ckpt"))
        json.dump(s.log, open(os.path.join(s.a.out, tag + ".json"), "w"), indent=1)

    def resume(s):
        p = os.path.join(s.a.out, f"long_reader_s{s.a.seed}.ckpt")
        if not os.path.exists(p): return
        z = torch.load(p, weights_only=False); s.g.load_state_dict(z["g"]); s.o.load_state_dict(z["o"]); s.opt.load_state_dict(z["opt"])
        s.step, s.log = z["step"], z["log"]; print("resumed at step", s.step, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="runs/r134_long_reader")
    ap.add_argument("--minutes", type=float, default=300); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=float(E("LR", 3e-4))); ap.add_argument("--mix_single", type=float, default=float(E("MIX_SINGLE", 0.5)))
    ap.add_argument("--pass_min", type=int, default=int(E("PASS_MIN", 60))); ap.add_argument("--pass_max", type=int, default=int(E("PASS_MAX", 250)))
    ap.add_argument("--bs_pass", type=int, default=16); ap.add_argument("--bs_single", type=int, default=128)
    ap.add_argument("--check_every", type=int, default=int(E("CHECK_EVERY", 2000))); ap.add_argument("--n_held", type=int, default=int(E("N_HELD", 300)))
    ap.add_argument("--max_books", type=int, default=0); ap.add_argument("--threads", type=int, default=int(E("THREADS", 4)))
    ap.add_argument("--big_vocab", default=E("BIG_VOCAB", ""))
    ap.add_argument("--init", default=E("INIT_READER", ""))                     # an earlier long_reader .pt to continue from
    ap.add_argument("--wiki_words", type=int, default=int(E("WIKI_WORDS", 0)))  # > 0: also read Simple English Wikipedia (this many words)
    ap.add_argument("--wiki_share", type=float, default=float(E("WIKI_SHARE", 0.5)))
    ap.add_argument("--no_marks", type=int, default=int(E("NO_MARKS", 0)))   # 1: passages without sentence ends (speech has no full stops)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    T = Trainer(a); T.load(); T.resume(); t0 = time.time()
    if not T.log["checks"]:
        c = T.check(); c.update(step=0, secs=0); T.log["checks"].append(c); print("before:", c, flush=True)
    losses = []
    while (time.time() - t0) / 60 < a.minutes and (not a.max_steps or T.step < a.max_steps):
        losses.append(T.train_batch())
        if T.step % 200 == 0: print(f"step {T.step}  train loss {np.mean(losses[-200:]):.3f}  {time.time() - t0:.0f} s", flush=True)
        if T.step % a.check_every == 0:
            c = T.check(); c.update(step=T.step, secs=round(time.time() - t0)); T.log["checks"].append(c); print("check:", c, flush=True); T.save()
    c = T.check(); c.update(step=T.step, secs=round(time.time() - t0), final=True); T.log["checks"].append(c); print("after:", c, flush=True)
    b = T.log["checks"][0]
    T.log["summary"] = dict(context_gain_before=b["context_gain"], context_gain_after=c["context_gain"], sentences_before=b["sentences"],
                            sentences_after=c["sentences"], sentence_guard_ok=c["sentences"] - b["sentences"] <= 0.05)
    T.save(final=True); print("summary:", T.log["summary"], flush=True)


if __name__ == "__main__":
    main()
