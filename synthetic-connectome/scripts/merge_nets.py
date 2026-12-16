"""Stage 117: merge copies of one VEGA network that were each trained further for a different goal.

Every copy must start from the same network (the base) and have the same layers. Each copy's change from the base
(its "task vector") is added back onto the base:

  sum   base + lam * (sum of the changes)                                   (task arithmetic)
  ties  keep only each change's largest fraction (--keep), let the changes vote on the sign of every weight,
        and average the changes that agree with the vote                      (TIES merging, Yadav et al. 2023)

A layer that only one copy has is taken from that copy.

  python merge_nets.py --base base.pt --nets a.pt b.pt --mode sum --lam 0.7 --out merged.pt
"""
import argparse

import torch


def merge(base, nets, mode="sum", lam=1.0, keep=0.2):
    out = {}
    for k, b in base.items():
        have = [n[k] for n in nets if k in n and n[k].shape == b.shape]
        if not torch.is_floating_point(b) or not have:
            out[k] = b.clone(); continue
        d = torch.stack([h.float() - b.float() for h in have])                    # each copy's change, one row each
        if mode == "ties":
            flat = d.reshape(len(have), -1); n_keep = max(1, int(keep * flat.shape[1]))
            cut = flat.abs().kthvalue(flat.shape[1] - n_keep + 1, dim=1).values  # each copy keeps its largest changes
            d = d * (d.abs() >= cut.view(-1, *[1] * (d.dim() - 1)))
            sign = torch.sign(d.sum(0))                                           # the vote: which way most of the change points
            agree = (torch.sign(d) == sign) & (d != 0)
            dm = (d * agree).sum(0) / agree.sum(0).clamp(min=1)
        else:
            dm = d.sum(0)
        out[k] = (b.float() + lam * dm).to(b.dtype)
    for n in nets:                                                                # layers only one copy has
        for k, v in n.items():
            if k not in out: out[k] = v.clone()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--mode", default="sum", choices=["sum", "ties"]); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--keep", type=float, default=0.2); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ld = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    base, nets = ld(a.base), [ld(p) for p in a.nets]
    m = merge(base, nets, a.mode, a.lam, a.keep); torch.save(m, a.out)
    num = sum(((m[k].float() - base[k].float()) ** 2).sum() for k in base if torch.is_floating_point(base[k]))
    den = sum((base[k].float() ** 2).sum() for k in base if torch.is_floating_point(base[k]))
    print(a.mode, "lam", a.lam, "relative change from base", round(float((num / den) ** .5), 3), "->", a.out)


if __name__ == "__main__":
    main()
