"""Stage 135 brain check: features of VEGA's ears for each story, at the fMRI volume times of LeBel et al. 2023, in the
format of brain-compare/fit.py (one array per story, Lanczos-downsampled with the dataset's own timing: volumes every
2.0 s, sound starting at 10 s).

  coch        the cochleagram (64 auditory-nerve channels)
  a1          learned A1 cells (128), rectified responses
  a1rand      the same A1 with random, never-learned fields
  belt_full   the belt's vector (256) for each heard word, placed at the word's middle
  belt_randa1 the same from the belt trained on the random A1
  wordrate / phonerate   words / speech sounds per volume (sound-level baseline)

    python ears_brain.py <seed>
"""
import json, os, sys
from pathlib import Path
import numpy as np, torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P)); sys.path.insert(0, str(P.parent))
import ears as E

LEBEL = os.environ.get("LEBEL", "/home/claude/dl/lebel"); OUT = Path(os.environ.get("BFEAT", "/home/claude/bfeat"))
OUT.mkdir(parents=True, exist_ok=True)
resp = json.load(open(f"{LEBEL}/respdict.json")); stories = sorted(resp)
torch.set_num_threads(4)


def timing(st):
    n = resp[st] - 5; tr = 2.0
    return (np.arange(n) * tr - 10.0) + tr / 2.0


def lanczos(data, old, new, window=3):
    cutoff = 1 / np.mean(np.diff(new)); t = (new[:, None] - old[None, :]) * cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        s = window * np.sin(np.pi * t) * np.sin(np.pi * t / window) / (np.pi ** 2 * t ** 2)
    s[t == 0] = 1.0; s[np.abs(t) > window] = 0.0
    return s @ data


def frames_to_tr(x, st):
    """100 Hz frames -> volumes: mean over each 0.5 s first (cheap), then Lanczos to the volume times."""
    k = 50; n = len(x) // k
    xm = x[:n * k].reshape(n, k, -1).mean(1); t = np.arange(n) * 0.5 + 0.25
    return lanczos(xm, t, timing(st)).astype(np.float32)


def main(seed):
    feats = {k: {} for k in ("coch", "a1", "a1rand", "wordrate", "phonerate")}
    a1n, mu, sd = E.load_a1(torch, seed, "full"); a1r, _, _ = E.load_a1(torch, seed, "randa1")
    belts = {}
    for cond in ("full", "randa1"):
        f = E.DATA / "models" / f"belt_{cond}_s{seed}.pt"
        if f.exists():
            ck = torch.load(f, weights_only=False)
            net = E.belt_net(torch, E.N_A1, len(ck["vocab"])); net.load_state_dict(ck["state"]); net.eval()
            belts[cond] = net; feats[f"belt_{cond}"] = {}
    for st in stories:
        c = np.load(E.DATA / "coch" / f"{st}.npy").astype(np.float32)
        x = torch.tensor(((c - mu) / sd).T[None])
        with torch.no_grad():
            a = a1n(x)[0, :, :c.shape[0]].T.numpy(); ar = a1r(x)[0, :, :c.shape[0]].T.numpy()
        feats["coch"][st] = frames_to_tr(c, st); feats["a1"][st] = frames_to_tr(a, st); feats["a1rand"][st] = frames_to_tr(ar, st)
        w = E.words_of(st); wt = np.array([(a_ + b_) / 2 for a_, b_, _ in w])
        ph = [(a_, b_) for a_, b_, t in E.tier(E.DATA / "tg" / f"{st}.TextGrid", "phone") if t.strip().lower() not in E.BAD]
        pt = np.array([(a_ + b_) / 2 for a_, b_ in ph])
        feats["wordrate"][st] = lanczos(np.ones((len(wt), 1)), wt, timing(st)).astype(np.float32)
        feats["phonerate"][st] = lanczos(np.ones((len(pt), 1)), pt, timing(st)).astype(np.float32)
        items = [(st, int(a_ * 100) - E.PAD, min(int(b_ * 100) + E.PAD, int(a_ * 100) - E.PAD + E.MAXF), ww) for a_, b_, ww in w]
        for cond, net in belts.items():
            front = a1n if cond == "full" else a1r
            vs = []
            with torch.no_grad():
                for k in range(0, len(items), 256):
                    xb, m, _ = E.batch(items[k:k + 256], {st: c}, mu, sd, {}, torch)
                    vs.append(net.embed(front(xb)[..., :xb.shape[-1]], m).numpy())
            feats[f"belt_{cond}"][st] = lanczos(np.concatenate(vs), wt, timing(st)).astype(np.float32)
        print(st, flush=True)
    for k, d in feats.items():
        np.savez(OUT / f"ears_{k}.npz", **d)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
