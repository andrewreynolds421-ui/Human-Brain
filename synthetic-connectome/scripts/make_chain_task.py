"""Stage 109: a harder multi-step task in bAbI format. Things sit inside containers inside containers;
'where is the ring?' needs one recall per link: ring -> jar -> box -> ... -> attic (depth containers = depth + 1 recalls).
Every container appears in one 'is in' sentence only, so each answer is certain. Sentences are shuffled and
two other chains are mixed in, so neither order nor recency gives the answer away."""
import os, sys, numpy as np
CONT = "box bag basket drawer cupboard jar pot bottle cup bowl trunk sack case barrel chest".split()
ITEM = "apple milk ring key letter book".split()
PLACE = "kitchen garden office bedroom cellar attic bathroom".split()

def story(rng, depth):
    items = rng.choice(ITEM, 3, replace=False); conts = list(rng.permutation(CONT)); sents, chains = [], []
    depths = [depth] + list(rng.integers(0, 4, 2))
    for it, d in zip(items, depths):
        path = [it] + [conts.pop() for _ in range(d)] + [rng.choice(PLACE)]
        chains.append([len(sents) + k for k in range(len(path) - 1)])
        sents += [f"The {path[k]} is in the {path[k + 1]}." for k in range(len(path) - 1)]
    order = rng.permutation(len(sents)); where = {int(o): i for i, o in enumerate(order)}
    lines = [sents[o] for o in order]; supp = [where[s] + 1 for s in chains[0]]
    return lines, f"Where is the {items[0]}?", path_answer(sents, chains[0]), supp

def path_answer(sents, ch): return sents[ch[-1]].split()[-1].rstrip(".")

def write(path, n, rng, depths):
    with open(path, "w") as f:
        for _ in range(n):
            d = int(rng.choice(depths)); lines, q, a, supp = story(rng, d)
            for i, l in enumerate(lines): f.write(f"{i + 1} {l}\n")
            f.write(f"{len(lines) + 1} {q}\t{a}\t{' '.join(map(str, supp))}\n")

def write_by_depth(path, n, rng, depths):
    """Stage 110: n stories at every depth, in depth order (the long-chain test of 11 Dec 2026: seed 1211, 300 per depth)."""
    with open(path, "w") as f:
        for d in depths:
            for _ in range(n):
                lines, q, a, supp = story(rng, d)
                for i, l in enumerate(lines): f.write(f"{i + 1} {l}\n")
                f.write(f"{len(lines) + 1} {q}\t{a}\t{' '.join(map(str, supp))}\n")

if __name__ == "__main__" and "--long" in sys.argv:                                     # Stage 110: same training stories (1-5 recalls), test 1-10 recalls
    out = sys.argv[1]; os.makedirs(os.path.join(out, "en-10k"), exist_ok=True); os.makedirs(os.path.join(out, "en"), exist_ok=True)
    write(os.path.join(out, "en-10k", "qa21_nested-containers_train.txt"), 10000, np.random.default_rng(21), [0, 1, 2, 3, 4])
    write_by_depth(os.path.join(out, "en", "qa21_nested-containers_test.txt"), 300, np.random.default_rng(1211), range(10))
elif __name__ == "__main__" and "--train8" in sys.argv:                               # Stage 111: training stories of 1-8 recalls, the same 1-10 test
    out = sys.argv[1]; os.makedirs(os.path.join(out, "en-10k"), exist_ok=True); os.makedirs(os.path.join(out, "en"), exist_ok=True)
    write(os.path.join(out, "en-10k", "qa21_nested-containers_train.txt"), 10000, np.random.default_rng(21), list(range(8)))
    write_by_depth(os.path.join(out, "en", "qa21_nested-containers_test.txt"), 300, np.random.default_rng(1211), range(10))
elif __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(os.path.join(out, "en-10k"), exist_ok=True); os.makedirs(os.path.join(out, "en"), exist_ok=True)
    write(os.path.join(out, "en-10k", "qa21_nested-containers_train.txt"), 10000, np.random.default_rng(21), [0, 1, 2, 3, 4])
    write(os.path.join(out, "en", "qa21_nested-containers_test.txt"), 1200, np.random.default_rng(2121), [0, 1, 2, 3, 4, 5])   # depth 5 = 6 recalls: never seen in training
