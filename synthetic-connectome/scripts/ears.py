"""Stage 135: VEGA's own ears, built from what is known about the cochlea and auditory cortex.

Nothing here is a borrowed speech model.  The parts:

  cochlea (FIXED, synth/cochlea.py)      sound -> 64 auditory-nerve channels, 100 frames a second
  A1, core auditory cortex (LEARNED, no labels)
      sparse code of cochleagram patches (64 channels x 160 ms): spectrotemporal receptive fields,
      as sparse coding of speech gives cells like A1's (Carlson, Ming & DeWeese 2012)
  belt / parabelt, superior temporal gyrus (LEARNED)
      a small network over A1 activity across a heard word -> one vector, trained to pick out the
      word VEGA hears (the speech of a story plus the words said, as a child hears words it knows)

Data: the 84 spoken stories of LeBel et al. 2023 (OpenNeuro ds003020, the same stories VEGA's reading is
compared to the brain on), each told by its own storyteller, with the time every word is said (TextGrids).
Whole stories are held out, so the test is words spoken by voices never heard in training.

Commands
  prep                     download each story, cochleagram it, keep only the cochleagram (wav deleted)
  a1      --seed N         learn A1's spectrotemporal fields; describe them
  words   --seed N --cond  learn word sounds, test on unseen storytellers
          cond: full | coch (no A1: the belt reads the cochleagram) | randa1 (A1 not learned)
                | shuffled (words paired with the wrong sounds)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
DATA = Path(os.environ.get("EARS_DATA", "/home/claude/ears"))
RES = Path(os.environ.get("EARS_RES", P / "results" / "ears"))
S3 = "https://s3.amazonaws.com/openneuro.org/ds003020"
BAD = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp", "", "{lg}", "{ns}", "{br}", "{sp}", "{ls}"}
TEST = ["wheretheressmoke", "adollshouse", "buck", "exorcism", "inamoment", "legacy", "naked", "odetostepfather",
        "sloth", "souls", "stagefright", "tildeath"]                                      # ASSUMED: 12 stories held out
DEV = ["avatar", "birthofanation", "cocoonoflove", "eyespy", "hangtime", "life"]          # for choosing settings


def tier(path, name):
    """(start, end, text) of one interval tier of a Praat TextGrid (long, short and chronological layouts)."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    if txt.startswith('"Praat chronological'):
        k = {"phone": "1", "word": "2"}[name]
        return [(float(a), float(b), c) for t, a, b, c in re.findall(r'^(\d+) ([\d.]+) ([\d.]+)\s*\n"(.*?)"', txt, re.M)
                if t == k]
    if "item [" not in txt:
        v = [x.strip() for x in txt.splitlines() if x.strip()][6:]
        out, i = {}, 1
        while i < len(v):
            nm = v[i].strip('"'); n = int(v[i + 3]); rows = v[i + 4:i + 4 + 3 * n]
            out[nm] = [(float(rows[j]), float(rows[j + 1]), rows[j + 2][1:-1]) for j in range(0, 3 * n, 3)]
            i += 4 + 3 * n + 1
        return out[name]
    for p in re.split(r'\n\s*item \[\d+\]:', txt):
        if re.search(r'name = "%s"' % name, p):
            return [(float(a), float(b), c) for a, b, c in
                    re.findall(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*?)"', p)]
    raise KeyError(name)


def words_of(story):
    out = []
    for a, b, c in tier(DATA / "tg" / f"{story}.TextGrid", "word"):
        w = c.lower().strip()
        if w in BAD or w.startswith("{"):
            continue
        w = re.sub(r"[^a-z']", "", w)
        if w:
            out.append((a, b, w))
    return out


def stories():
    return sorted(p.stem for p in (DATA / "tg").glob("*.TextGrid"))


# ---------------------------------------------------------------- prep
def prep_one(st):
    import soundfile as sf
    from synth.cochlea import cochlea
    out = DATA / "coch" / f"{st}.npy"
    if out.exists():
        return st, "kept"
    wav = DATA / "wav" / f"{st}.wav"
    subprocess.run(["curl", "-s", "--retry", "4", "-o", str(wav), f"{S3}/stimuli/{st}.wav"], check=True)
    x, fs = sf.read(wav, dtype="float32")
    np.save(out, cochlea(x, fs).astype(np.float16))
    wav.unlink()
    return st, f"{len(x) / fs / 60:.1f} min"


def prep(jobs):
    from concurrent.futures import ProcessPoolExecutor
    (DATA / "wav").mkdir(parents=True, exist_ok=True); (DATA / "coch").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        for st, msg in ex.map(prep_one, stories()):
            print(st, msg, flush=True)


# ---------------------------------------------------------------- shared
def split(st):
    return "test" if st in TEST else "dev" if st in DEV else "train"


def load_coch(names):
    return {st: np.load(DATA / "coch" / f"{st}.npy").astype(np.float32) for st in names}


# ---------------------------------------------------------------- A1
N_A1, KT = 128, 16                        # A1 cells; receptive field 16 frames = 160 ms (ASSUMED, A1 STRFs ~50-250 ms)
A1_L1 = float(os.environ.get("A1_L1", 1.0))   # ASSUMED; 0.3 left ~40 % of cells active (real A1 is sparser)


def a1_net(torch):
    nn = torch.nn

    class A1(nn.Module):
        """Convolutional sparse code: cells = ReLU(STRF * cochleagram - threshold); the cochleagram is rebuilt
        from the cells through the same fields (tied weights), with an L1 cost on activity (Olshausen & Field
        1996 sparse coding, in its feed-forward form)."""
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(N_A1, 64, KT) * 0.02)
            self.b = nn.Parameter(torch.zeros(N_A1))

        def forward(self, x):                                                            # x (B, 64, T)
            w = self.w / (self.w.flatten(1).norm(dim=1)[:, None, None] + 1e-6)
            return torch.relu(torch.nn.functional.conv1d(x, w, padding=KT // 2) - torch.relu(self.b)[None, :, None] - 0.1)

        def rebuild(self, a):
            w = self.w / (self.w.flatten(1).norm(dim=1)[:, None, None] + 1e-6)
            return torch.nn.functional.conv_transpose1d(a, w, padding=KT // 2)
    return A1()


def a1(seed, minutes=8.0):
    import torch
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(4)
    names = [s for s in stories() if split(s) == "train" and (DATA / "coch" / f"{s}.npy").exists()]
    C = load_coch(names)
    mu = np.mean([c.mean(0) for c in C.values()], 0)
    sd = np.sqrt(np.mean([((c - mu) ** 2).mean(0) for c in C.values()], 0)) + 1e-6
    net = a1_net(torch); opt = torch.optim.Adam(net.parameters(), 2e-3)
    t0, step, log = time.time(), 0, []
    while time.time() - t0 < minutes * 60:
        xs = []
        for _ in range(32):
            c = C[names[np.random.randint(len(names))]]; i = np.random.randint(len(c) - 200)
            xs.append((c[i:i + 200] - mu) / sd)
        x = torch.tensor(np.stack(xs)).transpose(1, 2)
        a = net(x); r = net.rebuild(a)[..., :x.shape[-1]]
        rec = ((r - x) ** 2).mean(); l1 = a.mean()
        loss = rec + A1_L1 * l1
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 200 == 0:
            log.append((step, float(rec), float(l1), float((a > 0).float().mean())))
            print("a1 step %d rec %.3f act %.3f active %.3f" % log[-1], flush=True)
    out = DATA / "models"; out.mkdir(exist_ok=True)
    torch.save({"state": net.state_dict(), "mu": mu, "sd": sd}, out / f"a1_s{seed}.pt")
    RES.mkdir(parents=True, exist_ok=True)
    w = net.w.detach().numpy()
    json.dump({"seed": seed, "steps": step, "log": log[-5:], "fields": describe_fields(w)},
              open(RES / f"a1_s{seed}.json", "w"), indent=1)


def describe_fields(w):
    """Where each learned field sits in frequency and time, how wide it is in each (cf. A1 STRFs)."""
    from synth.cochlea import CF
    out = {"best_freq_hz": [], "freq_width_ch": [], "time_width_ms": []}
    for k in w:
        e = np.abs(k)
        f, t = e.sum(1), e.sum(0)
        out["best_freq_hz"].append(int(CF[f.argmax()]))
        out["freq_width_ch"].append(int((f > f.max() / 2).sum()))
        out["time_width_ms"].append(int((t > t.max() / 2).sum() * 10))
    return {k: {"median": float(np.median(v)), "hist": np.histogram(v, 6)[0].tolist()} for k, v in out.items()} | \
        {"best_freq_by_cell": out["best_freq_hz"]}


def load_a1(torch, seed, cond):
    ck = torch.load(DATA / "models" / f"a1_s{seed}.pt", weights_only=False)
    if cond == "randa1":
        torch.manual_seed(seed)                                                          # the same random fields every time
    net = a1_net(torch)
    if cond != "randa1":
        net.load_state_dict(ck["state"])
    for p in net.parameters():
        p.requires_grad_(False)
    return net, ck["mu"], ck["sd"]


# ---------------------------------------------------------------- words
MIN_COUNT = int(os.environ.get("MIN_COUNT", 10))      # a word is learned if heard this often in training
PAD, MAXF = 5, 100                                    # 50 ms either side; at most 1 s


def word_sets(seed, cond):
    rng = np.random.default_rng(seed)
    data = {s: [] for s in ("train", "dev", "test")}
    for st in stories():
        if not (DATA / "coch" / f"{st}.npy").exists():
            continue
        for a, b, w in words_of(st):
            data[split(st)].append((st, int(a * 100) - PAD, min(int(b * 100) + PAD, int(a * 100) - PAD + MAXF), w))
    cnt = {}
    for _, _, _, w in data["train"]:
        cnt[w] = cnt.get(w, 0) + 1
    vocab = sorted((w for w, n in cnt.items() if n >= MIN_COUNT), key=lambda w: -cnt[w])
    ix = {w: i for i, w in enumerate(vocab)}
    if cond == "shuffled":                                                               # sounds paired with wrong words
        ws = [x[3] for x in data["train"]]; rng.shuffle(ws)
        data["train"] = [(s, a, b, w) for (s, a, b, _), w in zip(data["train"], ws)]
    return data, vocab, ix, cnt


def belt_net(torch, n_in, n_out):
    nn = torch.nn

    class Belt(nn.Module):
        """Belt / parabelt and STG: local spectrotemporal combinations (two conv layers), then a recurrent
        layer that integrates over the word, then one vector for the word (MODEL: the ventral 'what' stream
        of auditory cortex, Rauschecker & Scott 2009; word forms in mid-STG, DeWitt & Rauschecker 2012)."""
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv1d(n_in, 192, 5, padding=2)
            self.c2 = nn.Conv1d(192, 192, 5, padding=4, dilation=2)
            self.gru = nn.GRU(192, 192, batch_first=True, bidirectional=True)
            self.vec = nn.Linear(384 * 2, 256)
            self.out = nn.Linear(256, n_out)
            self.drop = nn.Dropout(0.2)

        def embed(self, x, m):                                                           # x (B,C,T), m (B,T)
            h = torch.relu(self.c1(x)); h = torch.relu(self.c2(h)).transpose(1, 2)
            h, _ = self.gru(self.drop(h))
            mm = m[..., None]
            mean = (h * mm).sum(1) / mm.sum(1).clamp(min=1); mx = (h - 1e4 * (1 - mm)).max(1).values
            return torch.tanh(self.vec(torch.cat([mean, mx], 1)))

        def forward(self, x, m):
            return self.out(self.drop(self.embed(x, m)))
    return Belt()


def batch(items, C, mu, sd, ix, torch):
    T = max(b - a for _, a, b, _ in items)
    x = np.zeros((len(items), T, 64), np.float32); m = np.zeros((len(items), T), np.float32)
    y = np.array([ix.get(w, -1) for *_, w in items])
    for i, (st, a, b, _) in enumerate(items):
        c = C[st]; a0 = max(a, 0); seg = c[a0:b]
        x[i, :len(seg)] = (seg - mu) / sd; m[i, :len(seg)] = 1
    return torch.tensor(x).transpose(1, 2), torch.tensor(m), torch.tensor(y)


def words(seed, cond, epochs=int(os.environ.get("EPOCHS", 12))):
    import torch
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    data, vocab, ix, cnt = word_sets(seed, cond)
    C = load_coch({st for part in data.values() for st, *_ in part})
    if cond in ("full", "randa1", "shuffled"):
        a1n, mu, sd = load_a1(torch, seed, cond); n_in = N_A1
        front = lambda x: a1n(x)[..., :x.shape[-1]]
    else:                                                                               # coch: no A1
        ck = torch.load(DATA / "models" / f"a1_s{seed}.pt", weights_only=False); mu, sd = ck["mu"], ck["sd"]
        n_in = 64; front = lambda x: x
    net = belt_net(torch, n_in, len(vocab))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    tr = [x for x in data["train"] if x[3] in ix]
    nb = len(tr) // 64; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * nb)
    t0 = time.time(); hist = []
    for ep in range(epochs):
        net.train(); order = np.random.permutation(len(tr)); tot = 0
        for k in range(nb):
            x, m, y = batch([tr[i] for i in order[k * 64:(k + 1) * 64]], C, mu, sd, ix, torch)
            loss = torch.nn.functional.cross_entropy(net(front(x), m), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        dv = evaluate(net, front, data["dev"], C, mu, sd, ix, torch)
        hist.append({"epoch": ep + 1, "loss": tot / nb, "dev_top1": dv["top1"], "min": (time.time() - t0) / 60})
        print(cond, seed, hist[-1], flush=True)
    te = evaluate(net, front, data["test"], C, mu, sd, ix, torch, detail=True, cnt=cnt, vocab=vocab)
    RES.mkdir(parents=True, exist_ok=True)
    out = {"config": {"seed": seed, "cond": cond, "epochs": epochs, "vocab": len(vocab), "min_count": MIN_COUNT,
                      "train_words": len(tr), "train_stories": len({s for s, *_ in tr}), "test_stories": TEST,
                      "minutes": round((time.time() - t0) / 60, 1)}, "history": hist, "test": te}
    json.dump(out, open(RES / f"words_{cond}_s{seed}.json", "w"), indent=1)
    (DATA / "models").mkdir(exist_ok=True)
    torch.save({"state": net.state_dict(), "vocab": vocab, "cond": cond}, DATA / "models" / f"belt_{cond}_s{seed}.pt")
    print(json.dumps({k: v for k, v in te.items() if not isinstance(v, (dict, list))}))


def evaluate(net, front, items, C, mu, sd, ix, torch, detail=False, cnt=None, vocab=None):
    net.eval()
    known = [x for x in items if x[3] in ix]
    hits1 = hits5 = 0; per = {}
    with torch.no_grad():
        for k in range(0, len(known), 256):
            part = known[k:k + 256]
            x, m, y = batch(part, C, mu, sd, ix, torch)
            lo = net(front(x), m); top = lo.topk(5, 1).indices
            h1 = (top[:, 0] == y).numpy(); h5 = (top == y[:, None]).any(1).numpy()
            hits1 += h1.sum(); hits5 += h5.sum()
            if detail:
                for (_, _, _, w), a in zip(part, h1):
                    per.setdefault(w, []).append(int(a))
    n = max(len(known), 1)
    out = {"top1": float(hits1 / n), "top5": float(hits5 / n), "tokens": len(known),
           "share_of_spoken_words_known": len(known) / max(len(items), 1)}
    if detail:
        bins = [(10, 30), (30, 100), (100, 1000), (1000, 10 ** 9)]
        out["by_training_count"] = {f"{a}-{b}": float(np.mean([np.mean(v) for w, v in per.items() if a <= cnt[w] < b] or [0]))
                                    for a, b in bins}
        acc = sorted(((float(np.mean(v)), w, len(v)) for w, v in per.items() if len(v) >= 5), reverse=True)
        out["best_words"] = [(w, round(a, 2), n) for a, w, n in acc[:15]]
        out["worst_words"] = [(w, round(a, 2), n) for a, w, n in acc[-15:]]
        out["chance_top1_most_common_word"] = float(np.mean([x[3] == vocab[0] for x in known]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", default="full")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.jobs)
    elif a.cmd == "a1":
        a1(a.seed, float(os.environ.get("A1_MIN", 8)))
    elif a.cmd == "words":
        words(a.seed, a.cond)
