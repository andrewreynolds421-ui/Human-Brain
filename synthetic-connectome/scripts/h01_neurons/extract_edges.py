"""S1 step 2 (neuron-level H01 wiring): one pass over the public H01 c3 synapse export
(gs://h01-release/data/20210729/c3/synapses/exported/, 333 Avro files, 159 GB, ~166 M synapses), keeping only
synapses whose presynaptic AND postsynaptic segments are classified neurons in the authors' cell table
(goog14r0s5c3_e_i_ratios_feb_2023.csv, github.com/ashapsoncoe/h01). Resumable: one small .npz per file.

    python -I extract_edges.py <cell table csv> <out dir> [workers]
"""
import csv, os, sys, json, time, tempfile, urllib.request
import numpy as np

BASE = "https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/exported/"


def files():
    names, tok = [], None
    while True:
        u = ("https://storage.googleapis.com/storage/v1/b/h01-release/o?prefix=data/20210729/c3/synapses/exported/"
             "&fields=nextPageToken,items(name,size)&maxResults=1000" + (f"&pageToken={tok}" if tok else ""))
        d = json.load(urllib.request.urlopen(u))
        names += [i["name"].rsplit("/", 1)[1] for i in d.get("items", []) if int(i["size"]) > 0 and "." not in i["name"].rsplit("/", 1)[1]]
        tok = d.get("nextPageToken")
        if not tok:
            return sorted(names)


def neuron_ids(path):
    ids = set()
    for r in csv.DictReader(open(path)):
        t = r["cell type"]
        if "neuron" in t:
            ids.add(int(r["segment id"]))
    return ids


def one(name, ids, out):
    dst = os.path.join(out, name + ".npz")
    if os.path.exists(dst):
        return
    import fastavro
    rows, n = None, 0
    for k in range(5):                                   # a cut-off download shows up as an Avro read error
        with tempfile.NamedTemporaryFile(dir=out, suffix=".avro") as tmp:
            try:
                urllib.request.urlretrieve(BASE + name, tmp.name)
                rows, n = [], 0
                with open(tmp.name, "rb") as f:
                    for x in fastavro.reader(f):
                        n += 1
                        a, b = x["pre_synaptic_site"]["neuron_id"], x["post_synaptic_partner"]["neuron_id"]
                        if a in ids and b in ids and a != b:
                            loc = x["location"]
                            rows.append((a, b, x["type"] or 0, loc["x"], loc["y"], loc["z"]))
                break
            except Exception as e:
                print(f"{name}: retry {k + 1} after {type(e).__name__}: {e}", flush=True)
                rows = None
                time.sleep(10 * (k + 1))
    if rows is None:
        raise RuntimeError(f"failed: {name}")
    arr = np.array(rows, dtype=np.int64).reshape(-1, 6)
    np.savez_compressed(dst + ".tmp.npz", syn=arr, n_total=n)
    os.replace(dst + ".tmp.npz", dst)
    print(f"{name}: {n} synapses, {len(arr)} neuron-to-neuron", flush=True)


if __name__ == "__main__":
    table, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    os.makedirs(out, exist_ok=True)
    ids = neuron_ids(table)
    names = files()
    print(f"{len(ids)} neurons, {len(names)} files", flush=True)
    if workers == 1:
        for nm in names:
            one(nm, ids, out)
    else:
        from multiprocessing import Pool
        with Pool(workers) as p:
            p.starmap(one, [(nm, ids, out) for nm in names])
