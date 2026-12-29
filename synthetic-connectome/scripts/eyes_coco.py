"""Stage 142: VEGA's eyes, trained on everyday photos and joined to VEGA's own reading.

Andrew (26 Dec): "lets try and train VEGAs eyes" - so that VEGA can put words to actual objects (21 Dec).
Stage 97 learned eyes from 6,000 photos (Flickr8k); its fixed retina and V1 added nothing, and the eyes were never
joined to the reader. Here, following the survey (lessons: much more data; learn from the unlabelled world first;
ground words in what is seen):

  data     COCO 2017 (Lin et al. 2014; Chen et al. 2015): 118,287 everyday photos, 5 descriptions each (people wrote
           them), and the objects in each photo (80 kinds; used for the tests only). 5,000 more photos for the tests.
  eyes     a ventral stream of learned layers (MODEL: V1 -> V2 -> V4 -> IT, each step coarser and more invariant;
           DiCarlo et al. 2012). Residual convolution layers, 32 -> 256 channels, 96x96 colour input.
  stage A  self-taught (no words): two glances at the same photo (different crops, colours) should look alike to IT,
           and unlike other photos - invariance learned from looking around a scene (temporal contiguity, Li & DiCarlo
           2008; SimCLR, Chen et al. 2020).
  stage B  words: the photo and VEGA's reading of its description are pulled together (the frozen reader's state at
           the end of the sentence, as VEGA reads); and the eyes name the words in the description, scored against
           VEGA's own word vectors (as Stage 136's ears), so a seen thing lands on the word VEGA already reads.

Conditions (stage B, same time): ssl_ground (A first, then B) | ground (B from scratch) | random (eyes left random,
only the links trained) | shuffled (descriptions paired with the wrong photos).

Tests on the 5,000 held-out photos:
  find     the right photo for a description among 1,000 (and the right description for a photo): recall at 1 / 5
  name     for each of the 80 kinds of object: does the eyes' word score rank the photos that contain it first (AP)

    python eyes_coco.py prep                       (GitHub machine: download COCO, 112x112 photos, descriptions)
    python eyes_coco.py ssl   --seed 0             (stage A; minutes EYES_MIN)
    python eyes_coco.py ground --seed 0 --cond C   (stage B, then the tests; needs VEGA's reader: env VEGA)
"""
import argparse, json, os, re, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np, torch

P = Path(__file__).resolve().parent
DATA = Path(os.environ.get("EYES_DATA", "/home/claude/eyes_coco"))
RES = Path(os.environ.get("EYES_RES", P.parent / "results" / "eyes_coco"))
S = 112                                          # stored size; the eyes see 96x96 crops
SEE = 96


# ---------------------------------------------------------------- data
def _decode(args):
    from PIL import Image
    zpath, names = args
    z = zipfile.ZipFile(zpath); out = np.zeros((len(names), S, S, 3), np.uint8)
    for i, n in enumerate(names):
        im = Image.open(z.open(n)).convert("RGB"); w, h = im.size; k = S / min(w, h)
        im = im.resize((max(S, round(w * k)), max(S, round(h * k))), Image.BICUBIC); w, h = im.size
        l, t = (w - S) // 2, (h - S) // 2
        out[i] = np.asarray(im.crop((l, t, l + S, t + S)))
    return out


def prep():
    from concurrent.futures import ProcessPoolExecutor
    DATA.mkdir(parents=True, exist_ok=True); tmp = Path(os.environ.get("EYES_TMP", "/tmp/coco_zip")); tmp.mkdir(parents=True, exist_ok=True)
    get = lambda f: subprocess.run(f"curl -sfL --retry 5 -o '{tmp / f}' 'http://images.cocodataset.org/{'annotations' if 'annot' in f else 'zips'}/{f}'",
                                   shell=True, check=True)
    get("annotations_trainval2017.zip"); A = zipfile.ZipFile(tmp / "annotations_trainval2017.zip")
    for part in ("val", "train"):
        caps = json.load(A.open(f"annotations/captions_{part}2017.json")); inst = json.load(A.open(f"annotations/instances_{part}2017.json"))
        cats = {c["id"]: c["name"] for c in inst["categories"]}
        ids = sorted(im["id"] for im in caps["images"]); fname = {im["id"]: im["file_name"] for im in caps["images"]}
        C = {i: [] for i in ids}; K = {i: set() for i in ids}
        for a in caps["annotations"]:
            C[a["image_id"]].append(a["caption"].strip())
        for a in inst["annotations"]:
            K[a["image_id"]].add(cats[a["category_id"]])
        del inst
        get(f"{part}2017.zip")
        names = [f"{part}2017/{fname[i]}" for i in ids]
        with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as ex:
            imgs = np.concatenate(list(ex.map(_decode, [(str(tmp / f"{part}2017.zip"), names[k:k + 500]) for k in range(0, len(names), 500)])))
        np.save(DATA / f"{part}_img.npy", imgs)
        json.dump({"ids": ids, "captions": [C[i] for i in ids], "objects": [sorted(K[i]) for i in ids],
                   "kinds": [cats[k] for k in sorted(cats)]}, open(DATA / f"{part}_meta.json", "w"))
        os.unlink(tmp / f"{part}2017.zip")
        print(part, imgs.shape, flush=True)


def load(part):
    return np.load(DATA / f"{part}_img.npy", mmap_mode="r"), json.load(open(DATA / f"{part}_meta.json"))


# ---------------------------------------------------------------- the eyes
class Block(torch.nn.Module):
    def __init__(s, a, b, stride):
        super().__init__(); nn = torch.nn
        s.c1 = nn.Conv2d(a, b, 3, stride, 1, bias=False); s.n1 = nn.BatchNorm2d(b)
        s.c2 = nn.Conv2d(b, b, 3, 1, 1, bias=False); s.n2 = nn.BatchNorm2d(b)
        s.sk = nn.Sequential() if stride == 1 and a == b else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(s, x):
        return torch.relu(s.n2(s.c2(torch.relu(s.n1(s.c1(x))))) + s.sk(x))


class Eyes(torch.nn.Module):
    """V1 (5x5 filters) -> V2 -> V4 -> IT -> one 256-d vector per photo"""
    def __init__(s, w=(32, 64, 128, 256)):
        super().__init__(); nn = torch.nn
        s.v1 = nn.Sequential(nn.Conv2d(3, w[0], 5, 2, 2, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU())
        s.v2 = nn.Sequential(Block(w[0], w[0], 1), Block(w[0], w[1], 2))
        s.v4 = nn.Sequential(Block(w[1], w[1], 1), Block(w[1], w[2], 2))
        s.it = nn.Sequential(Block(w[2], w[2], 1), Block(w[2], w[3], 2))
        s.register_buffer("mu", torch.tensor([0.47, 0.45, 0.41]).view(1, 3, 1, 1))
        s.register_buffer("sd", torch.tensor([0.27, 0.27, 0.28]).view(1, 3, 1, 1))

    def forward(s, x):                                                                   # x: uint8 (B, 96, 96, 3)
        x = (x.permute(0, 3, 1, 2).float() / 255 - s.mu) / s.sd
        return s.it(s.v4(s.v2(s.v1(x)))).mean((2, 3))


def crops(X, idx, rng, train=True, glance=False):
    """photos -> 96x96 views: random crops (+ for glances: zoom, flips, colour changes), centre crop for tests"""
    out = np.zeros((len(idx), SEE, SEE, 3), np.uint8)
    for k, i in enumerate(idx):
        im = X[i]
        if not train:
            o = (S - SEE) // 2; out[k] = im[o:o + SEE, o:o + SEE]; continue
        if glance:                                                                       # a glance: part of the scene, zoomed
            c = int(S * np.sqrt(rng.uniform(0.25, 1))); y, x = rng.integers(0, S - c + 1, 2)
            q = torch.from_numpy(np.ascontiguousarray(im[y:y + c, x:x + c])).permute(2, 0, 1)[None].float()
            im2 = torch.nn.functional.interpolate(q, size=(SEE, SEE), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        else:
            y, x = rng.integers(0, S - SEE + 1, 2); im2 = im[y:y + SEE, x:x + SEE].astype(np.float32)
        if rng.random() < 0.5:
            im2 = im2[:, ::-1]
        if glance:
            im2 = im2 * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)                    # light and contrast
            g = im2.mean(2, keepdims=True); im2 = g + (im2 - g) * (0 if rng.random() < 0.2 else rng.uniform(0.5, 1.5))
        out[k] = np.clip(im2, 0, 255)
    return torch.from_numpy(out)


def nt_xent(a, b, t=0.2):
    z = torch.nn.functional.normalize(torch.cat([a, b]), dim=1); n = len(a)
    sim = z @ z.T / t; sim.fill_diagonal_(-1e9)
    y = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
    return torch.nn.functional.cross_entropy(sim, y)


def ssl(seed, minutes=float(os.environ.get("EYES_MIN", 280))):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    X, _ = load("train"); X = np.ascontiguousarray(X)
    eyes = Eyes(); proj = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.ReLU(), torch.nn.Linear(512, 128))
    ps = list(eyes.parameters()) + list(proj.parameters()); opt = torch.optim.AdamW(ps, 1e-3, weight_decay=1e-4)
    ckp = DATA / f"eyes_ssl_s{seed}.pt"; step, hist = 0, []
    if ckp.exists():
        z = torch.load(ckp, weights_only=False); eyes.load_state_dict(z["eyes"]); proj.load_state_dict(z["proj"]); opt.load_state_dict(z["opt"]); step, hist = z["step"], z["hist"]
    t0 = time.time(); tot = n = 0; B = int(os.environ.get("EYES_B", 256))
    while time.time() - t0 < minutes * 60:
        idx = rng.integers(0, len(X), B)
        loss = nt_xent(proj(eyes(crops(X, idx, rng, glance=True))), proj(eyes(crops(X, idx, rng, glance=True))))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1; tot += loss.item(); n += 1
        if step % 50 == 0:
            hist.append({"step": step, "loss": tot / n, "photos_seen": step * B, "min": round((time.time() - t0) / 60, 1)}); tot = n = 0; print(hist[-1], flush=True)
        if step % 500 == 0:
            torch.save({"eyes": eyes.state_dict(), "proj": proj.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ckp)
    torch.save({"eyes": eyes.state_dict(), "proj": proj.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ckp)
    RES.mkdir(parents=True, exist_ok=True)
    json.dump({"seed": seed, "steps": step, "photos_seen": step * B, "hist": hist[-40:]}, open(RES / f"ssl_s{seed}.json", "w"), indent=1)


# ---------------------------------------------------------------- words (VEGA's reader)
def words_of(c):
    return re.findall(r"[a-z']+", c.lower())


def read_captions(M, caps):
    """each description, read by VEGA's frozen reader: its state after the last word (320-d), and the readable words"""
    import ears_reader as R, grow_vocab as GV
    seqs = [[i for i in (R.tok(M, w) for w in words_of(c)) if i is not None] for c in caps]
    out = torch.zeros(len(caps), 320)
    with torch.no_grad():
        order = np.argsort([len(q) for q in seqs])
        for k in range(0, len(order), 1024):
            part = order[k:k + 1024]; x = GV.pad([[1] + seqs[i] for i in part])
            o, _ = GV.read(M, x); L = torch.tensor([len(seqs[i]) for i in part])
            out[torch.from_numpy(part)] = o[torch.arange(len(part)), L]
    return out, seqs


KIND_WORD = {"person": "person", "traffic light": "light", "fire hydrant": "hydrant", "stop sign": "sign", "parking meter": "meter",
             "sports ball": "ball", "baseball bat": "bat", "baseball glove": "glove", "tennis racket": "racket", "wine glass": "glass",
             "hot dog": "hotdog", "potted plant": "plant", "dining table": "table", "cell phone": "phone", "teddy bear": "bear",
             "hair drier": "dryer"}


class Links(torch.nn.Module):
    """IT -> VEGA's words: a shared space for photos and VEGA's reading, and a naming head in VEGA's word-vector space"""
    def __init__(s):
        super().__init__(); nn = torch.nn
        s.img = nn.Linear(256, 256); s.cap = nn.Sequential(nn.Linear(320, 512), nn.ReLU(), nn.Linear(512, 256))
        s.name = nn.Linear(256, 128); s.t = nn.Parameter(torch.tensor(2.66)); s.ns = nn.Parameter(torch.tensor(10.0)); s.nb = nn.Parameter(torch.tensor(-6.0))

    def naming(s, f, Wv):
        return s.ns * torch.nn.functional.normalize(s.name(f), dim=1) @ torch.nn.functional.normalize(Wv, dim=1).T + s.nb


def ground(seed, cond, minutes=float(os.environ.get("EYES_MIN", 280))):
    import ears_reader as R
    torch.manual_seed(seed); rng = np.random.default_rng(seed); torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    F = torch.nn.functional
    X, meta = load("train"); X = np.ascontiguousarray(X); M = R.reader()
    caps = [c for cs in meta["captions"] for c in cs]; owner = np.array([i for i, cs in enumerate(meta["captions"]) for _ in cs])
    if cond == "shuffled":
        perm = rng.permutation(len(X)); owner = perm[owner]                              # every description goes to a wrong photo
    t0 = time.time(); CV, seqs = read_captions(M, caps); print(f"{len(caps)} descriptions read by VEGA in {time.time() - t0:.0f} s", flush=True)
    # the words to name: readable words in the descriptions of at least 20 photos
    from collections import Counter
    per = [set() for _ in range(len(X))]
    for j, q in enumerate(seqs):
        per[owner[j]].update(q)
    cnt = Counter(i for s_ in per for i in s_)
    vocab = torch.tensor(sorted(i for i, n in cnt.items() if n >= 20 and i > 3)); col = {int(i): k for k, i in enumerate(vocab)}
    Wv = R.word_vectors(M, vocab).detach()
    cap_of = [[] for _ in range(len(X))]
    for j, k in enumerate(owner):
        cap_of[k].append(j)
    eyes, links = Eyes(), Links()
    if cond == "ssl_ground":
        eyes.load_state_dict(torch.load(os.environ.get("EYES_SSL", DATA / f"eyes_ssl_s{seed}.pt"), weights_only=False)["eyes"])
    rp = Path(os.environ.get("EYES_RESUME", "")) if os.environ.get("EYES_RESUME") else None
    if rp and rp.exists():                                                               # continue an earlier stage B (fair-time control)
        z = torch.load(rp, weights_only=False); eyes.load_state_dict(z["eyes"]); links.load_state_dict(z["links"])
        print("continuing from", rp, "step", z["step"], flush=True)
    if cond == "random":
        for p in eyes.parameters():
            p.requires_grad_(False)
    ps = [{"params": [p for p in eyes.parameters() if p.requires_grad], "lr": 5e-4}, {"params": links.parameters(), "lr": 1e-3}]
    opt = torch.optim.AdamW(ps, weight_decay=1e-4)
    print(f"cond {cond}: {len(X)} photos, {len(vocab)} words to name", flush=True)
    step, hist, tot, n, B = 0, [], 0, 0, int(os.environ.get("EYES_B", 256)); t0 = time.time()
    while time.time() - t0 < minutes * 60:
        idx = rng.integers(0, len(X), B)
        if cond == "random":
            eyes.eval()
        f = eyes(crops(X, idx, rng))
        cj = torch.tensor([cap_of[i][rng.integers(len(cap_of[i]))] for i in idx])
        a = F.normalize(links.img(f), dim=1); b = F.normalize(links.cap(CV[cj]), dim=1)
        lg = a @ b.T * links.t.exp().clamp(max=100); y = torch.arange(B)
        l_find = (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2
        tgt = torch.zeros(B, len(vocab))
        for r, i in enumerate(idx):
            for j in cap_of[i]:
                for w in seqs[j]:
                    if w in col:
                        tgt[r, col[w]] = 1
        l_name = F.binary_cross_entropy_with_logits(links.naming(f, Wv), tgt)
        loss = l_find + 10 * l_name
        opt.zero_grad(); loss.backward(); opt.step(); step += 1; tot += loss.item(); n += 1
        if step % 50 == 0:
            hist.append({"step": step, "loss": tot / n, "find": l_find.item(), "name": l_name.item(), "min": round((time.time() - t0) / 60, 1)}); tot = n = 0; print(hist[-1], flush=True)
    torch.save({"eyes": eyes.state_dict(), "links": links.state_dict(), "vocab": vocab, "step": step, "hist": hist}, DATA / f"eyes_{cond}_s{seed}.pt")
    res = test(eyes, links, M, Wv, vocab)
    res.update({"cond": cond, "seed": seed, "steps": step, "photos_seen": step * B, "words_to_name": len(vocab), "hist": hist[-20:]})
    RES.mkdir(parents=True, exist_ok=True); json.dump(res, open(RES / f"ground_{cond}_s{seed}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "hist"}, indent=1)[:3000])


def ap(score, pos):
    o = np.argsort(-score); p = pos[o]
    hits = np.cumsum(p); return float((hits[p] / (np.flatnonzero(p) + 1)).mean()) if p.any() else float("nan")


def test(eyes, links, M, Wv, vocab):
    import ears_reader as R
    F = torch.nn.functional
    X, meta = load("val"); eyes.eval(); links.eval()
    with torch.no_grad():
        f = torch.cat([eyes(crops(X, range(k, min(k + 256, len(X))), None, train=False)) for k in range(0, len(X), 256)])
        a = F.normalize(links.img(f), dim=1)
        CV, _ = read_captions(M, [cs[0] for cs in meta["captions"]]); b = F.normalize(links.cap(CV), dim=1)
        r1 = r5 = q1 = q5 = 0; nf = 0; blocks = []
        for k in range(0, 5000, 1000):                                                   # the usual 5 x 1,000 split
            s = a[k:k + 1000] @ b[k:k + 1000].T; d = torch.arange(len(s))
            rk = (s.T.argsort(1, descending=True) == d[:, None]).float().argmax(1)       # description -> photo
            rq = (s.argsort(1, descending=True) == d[:, None]).float().argmax(1)         # photo -> description
            r1 += (rk < 1).sum().item(); r5 += (rk < 5).sum().item(); q1 += (rq < 1).sum().item(); q5 += (rq < 5).sum().item(); nf += len(s)
            blocks.append(dict(r1=(rk < 1).float().mean().item(), r5=(rk < 5).float().mean().item(), q1=(rq < 1).float().mean().item(), q5=(rq < 5).float().mean().item()))
        nm = links.naming(f, Wv).numpy()
    col = {int(i): k for k, i in enumerate(vocab)}; aps = {}
    for kind in meta["kinds"]:
        w = KIND_WORD.get(kind, kind); i = R.tok(M, w)
        if i is None or int(i) not in col:
            continue
        pos = np.array([kind in o for o in meta["objects"]])
        aps[kind] = ap(nm[:, col[int(i)]], pos)
    base = {kind: float(np.mean([kind in o for o in meta["objects"]])) for kind in aps}
    sel = lambda B: float(np.mean([(b["r5"] + b["q5"]) / 2 for b in B]))
    return {"choose_on": {"blocks": "1-2 of 5", "mean_r5": sel(blocks[:2])},                 # seed batches: pick the best on these photos,
            "report_on": {"blocks": "3-5 of 5", "mean_r5": sel(blocks[2:]),                # report on the other 3,000
                          "r1": float(np.mean([(b["r1"] + b["q1"]) / 2 for b in blocks[2:]]))},
            "find_photo_for_description": {"r1": r1 / nf, "r5": r5 / nf, "chance_r1": 0.001},
            "find_description_for_photo": {"r1": q1 / nf, "r5": q5 / nf},
            "name_objects": {"mean_ap": float(np.nanmean(list(aps.values()))), "chance_mean_ap": float(np.mean(list(base.values()))),
                             "kinds": len(aps), "ap": aps}}


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser(); ap_.add_argument("cmd"); ap_.add_argument("--seed", type=int, default=0); ap_.add_argument("--cond", default="ground")
    a = ap_.parse_args()
    sys.path.insert(0, str(P))
    if a.cmd == "prep":
        prep()
    elif a.cmd == "ssl":
        ssl(a.seed)
    elif a.cmd == "ground":
        ground(a.seed, a.cond)
