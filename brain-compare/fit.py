"""Voxelwise encoding models: predict one listener's cortex from a feature set, test on a story never used in fitting.

Ridge regression on the features delayed 1-4 volumes (2-8 s, the blood-flow lag); the ridge strength is chosen per
voxel on 15 held-out training stories, then the model is refit on all 83 and scored on the 84th story (heard 10 times,
averaged). Score = correlation between predicted and measured activity, per voxel.

    python fit.py UTS03 awake_h            # one feature set
    python fit.py UTS03 wordrate+phonerate # several joined with +
"""
import json, os, sys, time, numpy as np, torch
SUB, NAME = sys.argv[1], sys.argv[2]
FE, BY = "/home/claude/bfeat", f"/home/claude/by/{SUB}"; OUT = f"/home/claude/bres/{SUB}"; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
meta = json.load(open(f"{BY}/meta.json")); train, test = meta["train"], meta["test"]; edges = np.load(f"{BY}/edges.npy")
ALPHAS = np.logspace(0, 5, 16)


def z(a): return (a - a.mean(0)) / (a.std(0) + 1e-8)


def feats(stories):
    parts = []
    for nm in NAME.split("+"):
        f = np.load(f"{FE}/{nm}.npz"); parts.append([z(f[s][10:-5]) for s in stories])      # same trimming as the responses
    X = np.vstack([np.hstack(p) for p in zip(*parts)]).astype(np.float32)
    D = [np.vstack([np.zeros((d, X.shape[1]), np.float32), X[:-d]]) for d in (1, 2, 3, 4)]     # (story edges: a few TRs of bleed, as in the authors' code)
    return np.hstack(D)


def svd(X):
    U, S, Vt = torch.linalg.svd(torch.from_numpy(X), full_matrices=False); keep = S > S[0] * 1e-6
    return U[:, keep], S[keep], Vt[keep]


def corr(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)


t0 = time.time()
rng = np.random.default_rng(0); val = set(rng.choice(len(train), 15, replace=False).tolist())
rows = np.cumsum([0] + meta["nT"]); vi = np.concatenate([np.arange(rows[i], rows[i + 1]) for i in sorted(val)])
fi = np.setdiff1d(np.arange(rows[-1]), vi)
X = feats(train); Xt = feats([test]); Yt = np.load(f"{BY}/test.npy")
Uf, Sf, Vf = svd(X[fi]); Ua, Sa, Va = svd(X)
Pv = torch.from_numpy(X[vi]) @ Vf.T; Pt = torch.from_numpy(Xt) @ Va.T
r = np.zeros(meta["V"], np.float32); best = np.zeros(meta["V"], np.float32); pred = np.zeros_like(Yt)
for b in range(len(edges) - 1):
    Y = torch.from_numpy(np.load(f"{BY}/train_b{b}.npy", mmap_mode="r")[:].astype(np.float32))
    UtY = Uf.T @ Y[fi]; Yv = Y[vi].numpy(); sc = []
    for a in ALPHAS:
        sc.append(corr(((Pv * (Sf / (Sf ** 2 + a))) @ UtY).numpy(), Yv))
    ai = np.nan_to_num(np.array(sc)).argmax(0)
    UtY = Ua.T @ Y; P = np.zeros((Yt.shape[0], Y.shape[1]), np.float32)
    for k in np.unique(ai):
        m = np.where(ai == k)[0]; P[:, m] = ((Pt * (Sa / (Sa ** 2 + ALPHAS[k]))) @ UtY[:, m]).numpy()
    lo, hi = edges[b], edges[b + 1]; pred[:, lo:hi] = P; best[lo:hi] = ALPHAS[ai]
    r[lo:hi] = corr(P, Yt[:, lo:hi]); print(f"block {b}: mean r {r[lo:hi].mean():.4f}  ({time.time() - t0:.0f} s)", flush=True)
np.savez_compressed(f"{OUT}/{NAME}.npz", r=r, alpha=best, pred=pred.astype(np.float16))
ceil = np.load(f"{BY}/ceiling.npy"); good = ceil > np.quantile(ceil, 0.9)
print(json.dumps(dict(model=NAME, dims=int(X.shape[1] // 4), mean_r=float(r.mean()), mean_r_reliable10=float(r[good].mean()),
                      vox_r_over_0_2=int((r > 0.2).sum()), share_of_ceiling_reliable=float((r[good] / ceil[good]).mean()), secs=round(time.time() - t0))))
