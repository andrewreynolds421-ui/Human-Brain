"""Name each of UTS03's 95,556 cortical voxels by the FreeSurfer (Desikan-Killiany) region it lies in.
Points between the white-matter and pial surfaces of every vertex are carried into the functional volume with the
dataset's own pycortex transform; each voxel takes the region most of its points carry. Also writes each voxel's
position on the flattened cortex (for drawing maps)."""
import json, numpy as np, nibabel as nib
A = "/home/claude/dl/anat"
mask = np.asarray(nib.load(f"{A}/mask_thick.nii.gz").dataobj).T > 0                # (z, y, x), pycortex's order
idx = -np.ones(mask.shape, np.int64); idx[mask] = np.arange(mask.sum())
coord = np.array(json.load(open(f"{A}/matrices.xfm"))["coord"])
names_all, votes, flat = [], {}, {}
for h in ("lh", "rh"):
    wm = nib.load(f"{A}/wm_{h}.gii").darrays[0].data; pia = nib.load(f"{A}/pia_{h}.gii").darrays[0].data
    fl = nib.load(f"{A}/flat_{h}.gii").darrays[0].data
    lab, ct, names = nib.freesurfer.read_annot(f"{A}/{h}.aparc.annot"); names = [f"{h}.{n.decode()}" for n in names]
    off = len(names_all); names_all += names
    for f in np.linspace(0, 1, 6):
        p = wm * (1 - f) + pia * f; v = (coord @ np.c_[p, np.ones(len(p))].T).T[:, :3]
        i, j, k = np.round(v).astype(int).T
        ok = (i >= 0) & (j >= 0) & (k >= 0) & (k < mask.shape[0]) & (j < mask.shape[1]) & (i < mask.shape[2])
        vox = np.full(len(p), -1); vox[ok] = idx[k[ok], j[ok], i[ok]]
        for vv, ll, xy in zip(vox[vox >= 0], lab[vox >= 0], fl[vox >= 0, :2]):
            if ll < 0: continue
            votes.setdefault(vv, {}); votes[vv][off + ll] = votes[vv].get(off + ll, 0) + 1
            if f == 0.5: flat.setdefault(vv, []).append(xy + (0 if h == "lh" else [0, 0]))
V = int(mask.sum()); region = -np.ones(V, np.int64); xy = np.full((V, 2), np.nan, np.float32); hemi = np.zeros(V, np.int8)
for v, d in votes.items(): region[v] = max(d, key=d.get)
for v, pts in flat.items(): xy[v] = np.mean(pts, 0)
for v in range(V):
    if region[v] >= 0: hemi[v] = 1 if names_all[region[v]].startswith("rh") else 0
np.savez("/home/claude/by/UTS03/regions.npz", region=region, names=np.array(names_all), xy=xy, hemi=hemi)
print("voxels named:", int((region >= 0).sum()), "of", V)
