"""Stage 138: the ears learn to spell what they hear - listening while seeing the words (reading along).

Andrew (22 Dec): "since it knows words so well lets try it along with seeing the word itself". A child who is read to
while following the text learns which sounds go with which letters (phonics), and can then hear - and read - words it
never met. Here the ears hear a whole utterance while the text of it is in view, and learn to write it down letter by
letter. No word timings are needed: the letters are only in order, and the network finds where each one is
(connectionist temporal classification, Graves et al. 2006; MODEL for the link between the superior temporal gyrus
and the reading areas - the sound-to-spelling route that reading-along trains, Dehaene 2009 'Reading in the brain').

  cochlea (fixed) -> A1 (Stage 135, learned, frozen) -> belt (two conv layers + GRU, started from Stage 135's word
  belt) -> a second GRU layer -> one letter (or nothing) every 30 ms

Data: utterances (sound + its text).
  stories    LeBel et al. 2023, the 72 training stories cut at pauses (as Stage 137); held-out stories as before
  libri      LibriSpeech (Panayotov et al. 2015; public-domain audiobooks read aloud, CC BY 4.0): train-clean-100
             (about 100 hours, 251 readers), dev-clean for choosing; downloaded on GitHub's machines (`prep`).

Tests (held-out stories, storytellers never heard):
  letters    letter error rate of whole utterances (greedy decoding)
  words      each word (cut at the dataset's word timings) spelled, then looked up: the readable word nearest in spelling
             (edit distance) - right for words heard in training, and for words never heard

    python ears_spell.py prep_libri                  (GitHub machine: downloads and cochleagrams LibriSpeech)
    python ears_spell.py train --seed 0 [--libri]    (minutes: SPELL_MIN, default 300; resumes from its checkpoint)
    python ears_spell.py test  --seed 0
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np, torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P)); sys.path.insert(0, str(P.parent))
import ears as E

LETTERS = " abcdefghijklmnopqrstuvwxyz'"                     # index + 1 (0 = CTC blank)
LIBRI = Path(os.environ.get("LIBRI", E.DATA / "libri"))
MAXU = int(os.environ.get("SPELL_MAXF", 1500))              # longest utterance used, frames (15 s)
SUB = 3                                                     # letters are read out every 3rd frame (30 ms)
SUBSETS = os.environ.get("SUBSETS", "train-clean-100").split(",")   # LibriSpeech used with --libri (Stage 140: + train-clean-360)


def name(libri):
    """the speller's file tag: SPELL_NAME if set (Stage 140/141 arms), else _libri / nothing as in Stage 138"""
    return os.environ.get("SPELL_NAME") or ("_libri" if libri else "")


def enc(text):
    return [LETTERS.index(c) + 1 for c in text if c in LETTERS]


def dec(ids):
    out, last = [], 0
    for i in ids:
        if i != last and i != 0:
            out.append(LETTERS[i - 1])
        last = i
    return re.sub(" +", " ", "".join(out)).strip()


# ---------------------------------------------------------------- data
def story_utts(names):
    import ears_listen as L
    out = []
    for st in names:
        for u in L.utterances(st):
            a, b = int(u[0][0] * 100) - E.PAD, int(u[-1][1] * 100) + E.PAD
            if b - a <= MAXU:
                out.append((st, max(a, 0), b, " ".join(w for _, _, w in u)))
    return out


def prep_one(tar_part):
    """one LibriSpeech chapter folder -> (frames float16, offsets, texts)"""
    import soundfile as sf
    from synth.cochlea import cochlea
    d = Path(tar_part); out = d.parent / (d.name + ".npz")
    if out.exists():
        return str(out)
    texts = {}
    for f in d.glob("*.trans.txt"):
        for line in f.read_text().splitlines():
            k, t = line.split(" ", 1); texts[k] = t.lower()
    frames, offs, txt = [], [0], []
    for k in sorted(texts):
        x, fs = sf.read(d / f"{k}.flac", dtype="float32")
        c = cochlea(x, fs).astype(np.float16); frames.append(c); offs.append(offs[-1] + len(c)); txt.append(texts[k])
    np.savez(out, frames=np.concatenate(frames), offs=np.array(offs), texts=np.array(txt))
    for f in d.glob("*.flac"):                                                           # (disk: the sound is not kept)
        f.unlink()
    return str(out)


def prep_libri(subsets=("train-clean-100", "dev-clean")):
    from concurrent.futures import ProcessPoolExecutor
    LIBRI.mkdir(parents=True, exist_ok=True)
    for s in subsets:
        if not (LIBRI / "LibriSpeech" / s).exists():                                    # streamed: the archive never sits on disk
            for url in (f"https://www.openslr.org/resources/12/{s}.tar.gz", f"https://us.openslr.org/resources/12/{s}.tar.gz"):
                if subprocess.run(f"curl -sfL --retry 4 '{url}' | tar xz -C '{LIBRI}'", shell=True).returncode == 0:
                    break
        chapters = sorted(str(c) for spk in (LIBRI / "LibriSpeech" / s).iterdir() for c in spk.iterdir() if c.is_dir())
        with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as ex:
            done = list(ex.map(prep_one, chapters))
        z = [np.load(f) for f in done]
        frames = np.concatenate([q["frames"] for q in z]); texts = np.concatenate([q["texts"] for q in z])
        offs = [0]
        for q in z:
            offs += list(offs[-1] + q["offs"][1:])
        del z
        for f in done:
            os.unlink(f)
        np.savez(LIBRI / f"{s}.npz", frames=frames, offs=np.array(offs), texts=texts)
        print(s, "utterances", len(texts), "hours", round(len(frames) / 360000, 1), flush=True)
        import shutil; shutil.rmtree(LIBRI / "LibriSpeech" / s)


def prep_shard(subset, k, n):
    """Stage 140: one of n pieces of a LibriSpeech subset (chapters whose number is k mod n), so several machines share a
    large subset. The archive is streamed and each chapter is turned into a cochleagram as soon as it has arrived."""
    import tarfile
    from concurrent.futures import ProcessPoolExecutor
    tmp = LIBRI / f"part{k}"; tmp.mkdir(parents=True, exist_ok=True)
    urls = [os.environ["LIBRI_URL"]] if os.environ.get("LIBRI_URL") else [f"https://www.openslr.org/resources/12/{subset}.tar.gz",
                                                                       f"https://us.openslr.org/resources/12/{subset}.tar.gz"]
    done = []
    for attempt, url in enumerate(urls * 4):                                             # the archive server limits downloads
        time.sleep(attempt * 120 + (k * 45 if attempt == 0 else 0))
        import shutil; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        cur, futs, seen, late = None, [], set(), 0
        p = subprocess.Popen(["curl", "-sfL", "--retry", "4", url], stdout=subprocess.PIPE)
        with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as ex:
            try:
                tf = tarfile.open(fileobj=p.stdout, mode="r|gz"); members = iter(tf)
            except (tarfile.ReadError, EOFError, OSError) as e:
                print("download failed:", url, e, flush=True); p.kill(); continue
            try:
                for m in members:
                    q = m.name.split("/")                                                # LibriSpeech/<subset>/<reader>/<chapter>/<file>
                    if not m.isfile() or len(q) != 5 or int(q[3]) % n != k:
                        continue
                    d = tmp / q[2] / q[3]
                    if d != cur:
                        if cur is not None:
                            futs.append(ex.submit(prep_one, str(cur))); seen.add(cur)
                        late += d in seen; cur = d; d.mkdir(parents=True, exist_ok=True)
                    (d / q[4]).write_bytes(tf.extractfile(m).read())
            except (tarfile.ReadError, EOFError, OSError) as e:
                print("download broke off:", url, e, flush=True); p.kill(); [f.cancel() for f in futs]; continue
            if cur is not None:
                futs.append(ex.submit(prep_one, str(cur)))
            done = [f.result() for f in futs]
        if p.wait() == 0 and done:
            break
        print("incomplete download, again:", url, flush=True); done = []
    print(f"{subset} part {k}/{n}: {len(done)} chapters ({late} split in the archive)", flush=True)
    z = [np.load(f) for f in done]
    offs = [0]
    for q in z:
        offs += list(offs[-1] + q["offs"][1:])
    np.save(LIBRI / f"{subset}.{k}.frames.npy", np.concatenate([q["frames"] for q in z]))
    np.savez(LIBRI / f"{subset}.{k}.meta.npz", offs=np.array(offs), texts=np.concatenate([q["texts"] for q in z]))
    print("hours", round(offs[-1] / 360000, 1), flush=True)
    import shutil; shutil.rmtree(tmp)


def libri_utts(s):
    """a subset's utterances: (key, first frame, last frame, text); large subsets are kept on disk (memory-mapped)"""
    C, U = {}, []
    if (LIBRI / f"{s}.npz").exists():                                                    # Stage 138 format: one file
        z = np.load(LIBRI / f"{s}.npz"); parts = [(f"libri:{s}", z["frames"], z["offs"], z["texts"])]
    else:                                                                                # Stage 140: pieces
        parts = []
        for f in sorted(LIBRI.glob(f"{s}.*.frames.npy")):
            k = f.name.split(".")[1]; z = np.load(LIBRI / f"{s}.{k}.meta.npz")
            parts.append((f"libri:{s}.{k}", np.load(f, mmap_mode="r"), z["offs"], z["texts"]))
    for key, F, o, t in parts:
        C[key] = F
        U += [(key, int(o[i]), int(o[i + 1]), str(t[i])) for i in range(len(t)) if o[i + 1] - o[i] <= MAXU]
    return C, U


# ---------------------------------------------------------------- model
class Speller(torch.nn.Module):
    def __init__(s, belt=None):
        super().__init__()
        nn = torch.nn
        s.c1 = nn.Conv1d(E.N_A1, 192, 5, padding=2)
        s.c2 = nn.Conv1d(192, 192, 5, padding=4, dilation=2, stride=SUB)
        s.g1 = nn.GRU(192, 192, batch_first=True, bidirectional=True)
        s.g2 = nn.GRU(384, 192, batch_first=True, bidirectional=True)
        s.out = nn.Linear(384, len(LETTERS) + 1); s.drop = nn.Dropout(0.15)
        if belt is not None:                                                             # start from the word belt (Stage 135)
            s.c1.load_state_dict(belt.c1.state_dict()); s.c2.load_state_dict(belt.c2.state_dict()); s.g1.load_state_dict(belt.gru.state_dict())

    def forward(s, a):                                                                   # a: A1 activity (B, 128, T) -> (B, T/3, 29)
        h = torch.relu(s.c1(a)); h = torch.relu(s.c2(h)).transpose(1, 2)                 # one step every 30 ms
        h, _ = s.g1(s.drop(h)); h, _ = s.g2(s.drop(h))
        return s.out(s.drop(h)).log_softmax(-1)


def batch(items, C, mu, sd):
    T = max(b - a for _, a, b, _ in items)
    x = np.zeros((len(items), T, 64), np.float32); lens = []
    for i, (k, a, b, _) in enumerate(items):
        seg = C[k][a:b].astype(np.float32); x[i, :len(seg)] = (seg - mu) / sd; lens.append(len(seg))
    return torch.tensor(x).transpose(1, 2), torch.tensor(lens)


def setup(seed):
    a1n, mu, sd = E.load_a1(torch, seed, "full")
    ck = torch.load(E.DATA / "models" / f"belt_full_s{seed}.pt", weights_only=False)
    belt = E.belt_net(torch, E.N_A1, len(ck["vocab"])); belt.load_state_dict(ck["state"])
    return a1n, mu, sd, belt


def train(seed, libri, minutes=float(os.environ.get("SPELL_MIN", 300))):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    a1n, mu, sd, belt = setup(seed)
    names = [s for s in E.stories() if E.split(s) == "train"]
    C = E.load_coch(names); utts = story_utts(names)
    if libri:
        for sub in SUBSETS:
            Cl, ul = libri_utts(sub); C.update(Cl); utts += ul
    utts.sort(key=lambda u: u[2] - u[1])                                                 # batches of similar length
    net = Speller(belt); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    ckp = E.DATA / "models" / f"speller_s{seed}{name(libri)}.pt"; step, hist = 0, []
    if not ckp.exists() and os.environ.get("SPELL_INIT"):                                # Stage 141: start from the self-taught ears
        z = torch.load(os.environ["SPELL_INIT"], weights_only=False)["state"]
        print("from", os.environ["SPELL_INIT"], net.load_state_dict({k: v for k, v in z.items() if not k.startswith(("out.", "head.", "mask"))}, strict=False), flush=True)
    if ckp.exists():
        z = torch.load(ckp, weights_only=False); net.load_state_dict(z["state"]); opt.load_state_dict(z["opt"]); step, hist = z["step"], z["hist"]
        print("resumed at step", step, flush=True)
    ctc = torch.nn.CTCLoss(zero_infinity=True); FR = 60000                              # frames per batch (10 min of speech)
    groups, cur, cf = [], [], 0
    for u in utts:
        if cur and (len(cur) + 1) * (u[2] - u[1]) > FR:
            groups.append(cur); cur = []
        cur.append(u)
    groups.append(cur)
    print(f"{len(utts)} utterances, {sum(u[2] - u[1] for u in utts) / 360000:.1f} h, {len(groups)} batches a pass", flush=True)
    t0 = time.time(); tot = n = 0
    while time.time() - t0 < minutes * 60:
        g = groups[np.random.randint(len(groups))]
        x, lens = batch(g, C, mu, sd)
        with torch.no_grad():
            a = a1n(x)[..., :x.shape[-1]]
        lp = net(a); ol = (lens - 1) // SUB + 1
        ys = [torch.tensor(enc(u[3])) for u in g]
        loss = ctc(lp.transpose(0, 1), torch.cat(ys), ol, torch.tensor([len(y) for y in ys]))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        step += 1; tot += loss.item(); n += 1
        if step % int(os.environ.get("SPELL_LOG", 100)) == 0:
            hist.append({"step": step, "ctc": tot / n, "min": round((time.time() - t0) / 60, 1)}); tot = n = 0
            print(hist[-1], flush=True)
        if step % 500 == 0:
            torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ckp)
    torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ckp)


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Lexicon:
    """the words VEGA can read, looked up by spelling: the nearest by edit distance (ties: the commoner word)"""
    def __init__(s, words):
        s.words = list(words); s.cache = {}

    def nearest(s, x):
        from rapidfuzz import process
        from rapidfuzz.distance import Levenshtein
        if x not in s.cache:
            s.cache[x] = process.extractOne(x, s.words, scorer=Levenshtein.distance)[0] if x else ""
        return s.cache[x]


def spell_words(net, a1n, mu, sd, items, C):
    """each (key, a, b, word) item -> the letters the ears write for it"""
    out = []
    net.eval()
    with torch.no_grad():
        for k in range(0, len(items), 128):
            part = items[k:k + 128]
            x, lens = batch(part, C, mu, sd)
            lp = net(a1n(x)[..., :x.shape[-1]])
            for i, L in enumerate((lens - 1) // SUB + 1):
                out.append(dec(lp[i, :L].argmax(-1).tolist()))
    return out


def test(seed, libri):
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    import ears_reader as R
    a1n, mu, sd, belt = setup(seed)
    tag = name(libri)
    net = Speller(); net.load_state_dict(torch.load(E.DATA / "models" / f"speller_s{seed}{tag}.pt", weights_only=False)["state"])
    C = E.load_coch(E.TEST)
    utts = story_utts(E.TEST)
    hyp = spell_words(net, a1n, mu, sd, utts, C)
    cer = sum(edit(h, u[3]) for h, u in zip(hyp, utts)) / sum(len(u[3]) for u in utts)
    wer = sum(edit(h.split(), u[3].split()) for h, u in zip(hyp, utts)) / sum(len(u[3].split()) for u in utts)
    M = R.reader(); allr = R.readable(M)
    lex = Lexicon([M.itos[int(i)] for i in allr])                                       # readable words, commonest first
    data, vocab, ix, cnt = E.word_sets(seed, "full")
    heard_train = set(w for *_, w in data["train"])
    items = [x for x in data["test"] if R.tok(M, x[3]) is not None]
    sp = spell_words(net, a1n, mu, sd, items, C)
    exact = np.array([s.replace(" ", "") == w.replace("'", "'") for s, (*_, w) in zip(sp, items)])
    look = np.array([lex.nearest(s.replace(" ", "")) == M.itos[R.tok(M, w)] for s, (*_, w) in zip(sp, items)])
    seen = np.array([w in heard_train for *_, w in items])
    out = {"config": {"seed": seed, "libri": libri, "test_utterances": len(utts), "test_words": len(items),
                      "unheard_words": int((~seen).sum())},
           "letters": {"letter_error_rate": cer, "word_error_rate_greedy": wer},
           "words_heard_in_training": {"spelled_exactly": float(exact[seen].mean()), "looked_up_right": float(look[seen].mean())},
           "words_never_heard": {"spelled_exactly": float(exact[~seen].mean()), "looked_up_right": float(look[~seen].mean())},
           "examples": [(u[3], h) for u, h in list(zip(utts, hyp))[:8]]}
    E.RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(E.RES / f"spell_s{seed}{tag}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

BETAS = [0, 0.25, 0.5, 1, 1.5, 2, 3, 5, 1000]                                           # 0: whole words only; 1000: spelling only
GATES = [-0.5, -1, -2, -3, -4]                  # "g-x": trust whole words when sure (log p >= x), else spell (negative betas code gates)
MIXES = BETAS + GATES


def dual_parts(hnet, snet, a1n, mu, sd, items, C, words, T):
    """both routes for each heard word: the whole-word route's log-probability of every readable word (Stage 136)
    and the edit distance from what the ears spelled to every readable word (Stage 138)"""
    import ears_reader as R
    from rapidfuzz.process import cdist
    from rapidfuzz.distance import Levenshtein
    H = R.heard_vectors(hnet, a1n, items, C, mu, sd)
    with torch.no_grad():
        lp = torch.log_softmax(R.cos_logits(H, T, hnet.scale), 1)
    sp = [x.replace(" ", "") for x in spell_words(snet, a1n, mu, sd, items, C)]
    D = torch.from_numpy(cdist(sp, words, scorer=Levenshtein.distance, dtype=np.int32, workers=-1)).float()
    return lp, D


def dual_pick(hnet, snet, a1n, mu, sd, items, C, words, T, betas):
    """the word each route-mix picks: argmax of log p(word | sound) - beta * spelling distance; one list per beta"""
    out = [[] for _ in betas]
    for k in range(0, len(items), 512):
        lp, D = dual_parts(hnet, snet, a1n, mu, sd, items[k:k + 512], C, words, T)
        sp_pick = (lp - 1000 * D).argmax(1); mx, wd = lp.max(1)
        for j, b in enumerate(betas):
            out[j] += ((lp - b * D).argmax(1) if b >= 0 else torch.where(mx >= b, wd, sp_pick)).tolist()
    return out


def dual(seed, libri):
    """Stage 139: both routes together, as readers use them (Coltheart et al. 2001): whole words, and spelling.
    One mixing weight, chosen on the 6 dev stories; scored on the 12 test stories"""
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    import ears_reader as R
    M, data, vocab, cnt, a1n, mu, sd, belt = R.setup(seed)
    hck = torch.load(E.DATA / "models" / f"hear2read_s{seed}.pt", weights_only=False)
    hnet = R.Hear2Read(belt); hnet.load_state_dict(hck["state"]); hnet.eval()
    tag = name(libri)
    snet = Speller(); snet.load_state_dict(torch.load(E.DATA / "models" / f"speller_s{seed}{tag}.pt", weights_only=False)["state"])
    allr = R.readable(M); words = [M.itos[int(i)] for i in allr]; T = R.word_vectors(M, allr)
    col = {int(i): k for k, i in enumerate(allr)}
    heard_train = set(w for *_, w in data["train"]); tgt = set(int(i) for i in hck["targets"])
    res = {"config": {"seed": seed, "libri": libri, "readable_words": len(words), "mixes": "beta >= 0: log p(word|sound) - beta * spelling distance; beta < 0: whole word if its log p >= beta, else spelling"}}
    for part in ("dev", "test"):
        items = [x for x in data[part] if R.tok(M, x[3]) is not None][:int(os.environ.get("DUAL_N", 10 ** 9))]
        C = E.load_coch({st for st, *_ in items})
        y = np.array([col[R.tok(M, w)] for *_, w in items]); seen = np.array([w in heard_train for *_, w in items])
        picks = dual_pick(hnet, snet, a1n, mu, sd, items, C, words, T, MIXES)
        res[part] = {"words": len(items), "never_heard": int((~seen).sum()),
                     "by_beta": [{"beta": b, "all": float((np.array(p) == y).mean()), "heard": float((np.array(p) == y)[seen].mean()),
                                  "never_heard": float((np.array(p) == y)[~seen].mean())} for b, p in zip(MIXES, picks)]}
        print(part, json.dumps(res[part]), flush=True)
    best = max(res["dev"]["by_beta"], key=lambda r: r["all"])["beta"]
    res["chosen_beta_on_dev"] = best
    res["test_at_chosen"] = next(r for r in res["test"]["by_beta"] if r["beta"] == best)
    E.RES.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(E.RES / f"dual_s{seed}{tag}.json", "w"), indent=1)
    print(json.dumps(res["test_at_chosen"]), "beta", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--libri", action="store_true"); a = ap.parse_args()
    if a.cmd == "prep_libri":
        prep_libri()
    elif a.cmd == "prep_shard":                                                          # SUBSET, SHARD, SHARDS
        prep_shard(os.environ["SUBSET"], int(os.environ["SHARD"]), int(os.environ["SHARDS"]))
    elif a.cmd == "train":
        train(a.seed, a.libri)
    elif a.cmd == "test":
        test(a.seed, a.libri)
    elif a.cmd == "dual":
        dual(a.seed, a.libri)
