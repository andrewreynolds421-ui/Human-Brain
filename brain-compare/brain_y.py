"""One listener's (UTS03) cortex responses for the 83 training stories, written voxel-block by voxel-block (float32) so
the fit can read one block at a time; and the held-out story (10 repeats) with its noise ceiling."""
import json, os, sys, numpy as np, h5py
LEBEL = "/home/claude/dl/lebel"; SUB = sys.argv[1] if len(sys.argv) > 1 else "UTS03"; OUT = f"/home/claude/by/{SUB}"; os.makedirs(OUT, exist_ok=True)
TEST = "wheretheressmoke"; NB = 10
resp = json.load(open(f"{LEBEL}/respdict.json")); train = sorted(s for s in resp if s != TEST)
nT = [resp[s] - 20 for s in train]; T = sum(nT)
V = h5py.File(f"{LEBEL}/{SUB}/{TEST}.hf5", "r")["data"].shape[1]
edges = np.linspace(0, V, NB + 1).astype(int)
mm = [np.lib.format.open_memmap(f"{OUT}/train_b{b}.npy", "w+", np.float16 if os.environ.get("HALF") else np.float32, (int(T), int(edges[b + 1] - edges[b]))) for b in range(NB)]
r0 = 0
for s, n in zip(train, nT):
    d = h5py.File(f"{LEBEL}/{SUB}/{s}.hf5", "r")["data"][:].astype(np.float32); assert d.shape[0] == n, (s, d.shape, n)
    d = np.nan_to_num(d)
    for b in range(NB): mm[b][r0:r0 + n] = d[:, edges[b]:edges[b + 1]]
    r0 += n; print(s, n, flush=True)
for m in mm: m.flush()
f = h5py.File(f"{LEBEL}/{SUB}/{TEST}.hf5", "r"); test = np.nan_to_num(f["data"][:].astype(np.float32)); reps = np.nan_to_num(f["individual_repeats"][:].astype(np.float32))
np.save(f"{OUT}/test.npy", test)
# noise ceiling: how well the mean of 5 repeats predicts the mean of the other 5, over many splits, Spearman-Brown to 10 repeats
rng = np.random.default_rng(0); cs = []
def zc(a): a = a - a.mean(0); return a / (np.sqrt((a ** 2).sum(0)) + 1e-12)
for _ in range(20):
    p = rng.permutation(reps.shape[0]); a = reps[p[:5]].mean(0); b = reps[p[5:]].mean(0); cs.append((zc(a) * zc(b)).sum(0))
r = np.mean(cs, 0); ceil = np.sqrt(np.clip(2 * r / (1 + r), 0, None))            # max correlation a perfect model could get with the 10-repeat mean
np.save(f"{OUT}/ceiling.npy", ceil.astype(np.float32)); np.save(f"{OUT}/edges.npy", edges)
json.dump(dict(train=train, nT=nT, V=int(V), test=TEST), open(f"{OUT}/meta.json", "w"))
print("ceiling: median", float(np.median(ceil)), "voxels > 0.4:", int((ceil > 0.4).sum()), "of", V)
