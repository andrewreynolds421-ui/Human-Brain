"""Summaries of the encoding-model runs: whole-cortex numbers with bootstrap intervals, paired model differences,
and a region table (FreeSurfer regions). Bootstrap = resampling 10-volume (20 s) blocks of the held-out story."""
import json, os, sys, numpy as np
SUB = sys.argv[1] if len(sys.argv) > 1 else "UTS03"
BY, RES = f"/home/claude/by/{SUB}", f"/home/claude/bres/{SUB}"
Y = np.load(f"{BY}/test.npy"); ceil = np.load(f"{BY}/ceiling.npy"); good = ceil > np.quantile(ceil, 0.9)
models = [m[:-4] for m in sorted(os.listdir(RES)) if m.endswith(".npz")]
P = {m: np.load(f"{RES}/{m}.npz")["pred"].astype(np.float32) for m in models}
T = Y.shape[0]; nb = T // 10; rng = np.random.default_rng(0)
boots = [np.concatenate([np.arange(b * 10, b * 10 + 10) for b in rng.integers(0, nb, nb)]) for _ in range(200)]


def corr(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)


Yg = Y[:, good]; out = {}
for m in models:
    pg = P[m][:, good]; full = corr(pg, Yg).mean()
    bs = np.array([corr(pg[i], Yg[i]).mean() for i in boots])
    out[m] = dict(mean_r_reliable=float(full), ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], boot=bs,
                  mean_r_all=float(corr(P[m], Y).mean()), share_ceiling=float((corr(pg, Yg) / ceil[good]).mean()))
print(f"{SUB}: {good.sum()} most reliable voxels (top 10 % by repeat reliability, ceiling >= {ceil[good].min():.2f}); held-out story {T} volumes")
for m in sorted(models, key=lambda k: -out[k]["mean_r_reliable"]):
    o = out[m]; print(f"  {m:28s} r={o['mean_r_reliable']:.3f} [{o['ci'][0]:.3f}, {o['ci'][1]:.3f}]  all-cortex r={o['mean_r_all']:.3f}  share of ceiling={o['share_ceiling']:.2f}")
pairs = [("awake_h", "random_h"), ("awake_h", "awake_emb"), ("awake_emb", "random_emb"), ("night_words_h", "awake_h"), ("night_all_h", "awake_h"),
         ("awake_h", "eng1000"), ("eng1000+awake_h", "eng1000"), ("wordrate+phonerate+awake_h", "wordrate+phonerate"), ("awake_surprisal", "wordrate+phonerate"),
         ("long_h_long_reader_ctx1", "awake_h_ctx1"), ("long_h_long_reader_ctx20", "awake_h"), ("long_h_long_reader_ctx50", "awake_h_ctx50"),
         ("long_h_stream_ctx20", "awake_h"), ("long_h_stream_ctx50", "awake_h_ctx50"), ("long_h_long_reader_ctx50", "long_h_long_reader_ctx1"),
         ("eng1000", "long_h_long_reader_ctx20"),
         ("long_h_wiki_ctx1", "long_h_long_reader_ctx1"), ("long_h_wiki_ctx20", "long_h_long_reader_ctx20"), ("long_h_wiki_ctx50", "long_h_long_reader_ctx50"),
         ("long_h_wiki_ctx20", "awake_h"), ("long_h_wiki_ctx50", "long_h_wiki_ctx1"), ("eng1000", "long_h_wiki_ctx20")]
diffs = {}
for a, b in pairs:
    if a in out and b in out:
        d = out[a]["boot"] - out[b]["boot"]; dd = out[a]["mean_r_reliable"] - out[b]["mean_r_reliable"]
        p = float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))); diffs[f"{a} - {b}"] = dict(diff=dd, ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], p=p)
        print(f"  {a} minus {b}: {dd:+.3f}  95% CI [{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]  p~{p:.3f}")
reg = {}
if os.path.exists(f"{BY}/regions.npz"):
    z = np.load(f"{BY}/regions.npz"); r, names = z["region"], z["names"]
    R = {m: np.load(f"{RES}/{m}.npz")["r"] for m in models}
    for i in np.unique(r[r >= 0]):
        sel = r == i
        if sel.sum() < 80: continue
        reg[str(names[i])] = dict(n=int(sel.sum()), ceiling=float(ceil[sel].mean()), **{m: float(R[m][sel].mean()) for m in models})
json.dump(dict(models={m: {k: v for k, v in o.items() if k != "boot"} for m, o in out.items()}, diffs=diffs, regions=reg),
          open(f"{RES}/../{SUB}_summary.json", "w"), indent=1)
