"""Build data/microns_column.npz from the public MICrONS files (see synth/microns_wiring.py for the sources).

    # 1. column neurons -> root ids (exact soma-position match), 2. keep column-to-column synapses (51 GB stream):
    python -I prepare.py cells <coarse_types.csv> <nucleus_detection_v0.csv> <out column_cells.csv>
    cut -d, -f3 column_cells.csv | tail -n +2 | sort -u > roots.txt
    curl -s https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/minnie65/synapse_graph/synapses_pni_2.csv \
      | awk -F, 'NR==FNR{a[$1];next} ($7 in a)&&($12 in a)' roots.txt - > col_syn.csv
    python -I prepare.py pack column_cells.csv col_syn.csv <out .npz>
"""
import csv, sys
import numpy as np


def cells(types, nuclei, out):
    pos = {(r[4], r[5], r[6]): (r[0], r[3]) for r in csv.reader(open(nuclei))}
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow(["col_id", "nucleus_id", "root_id", "ei", "x", "y", "z"])
        for r in csv.reader(open(types)):
            if r[2] in ("aibs_coarse_excitatory", "aibs_coarse_inhibitory"):
                nid, root = pos[(r[4], r[5], r[6])]
                w.writerow([r[0], nid, root, r[3], r[4], r[5], r[6]])


def pack(cells_csv, syn_csv, out):
    rows = list(csv.DictReader(open(cells_csv)))
    idx = {r["root_id"]: i for i, r in enumerate(rows)}
    pair = {}
    n_syn = 0
    for r in csv.reader(open(syn_csv)):
        a, b = idx[r[6]], idx[r[11]]
        if a == b:
            continue
        n_syn += 1
        c, s = pair.get((a, b), (0, 0.0))
        pair[(a, b)] = (c + 1, s + float(r[15]))
    k = np.array(list(pair.keys()))
    v = np.array(list(pair.values()))
    np.savez_compressed(out, y_um=np.array([float(r["y"]) * 4 / 1000 for r in rows], np.float32),
                        x_um=np.array([float(r["x"]) * 4 / 1000 for r in rows], np.float32),
                        z_um=np.array([float(r["z"]) * 40 / 1000 for r in rows], np.float32),
                        exc=np.array([r["ei"] == "excitatory" for r in rows]),
                        root=np.array([int(r["root_id"]) for r in rows], np.int64),
                        pre=k[:, 0], post=k[:, 1], count=v[:, 0].astype(np.int32), size=v[:, 1].astype(np.float32))
    print(f"{len(rows)} neurons, {n_syn} synapses, {len(k)} connected pairs, density {len(k) / len(rows) ** 2:.4f}")


E_LAYER = {"23P": "L23", "4P": "L4", "5P-IT": "L5", "5P-PT": "L5", "5P-NP": "L5", "6P-IT": "L6", "6P-CT": "L6",
           "6P-U": "L6", "WM-P": "L6"}
I_CLASS = {"BC": "F", "MC": "N", "BPC": "N", "NGC": "N", "Unsure I": "N"}   # ASSUMED: basket cells = fast-spiking


def pack1412(types_gz, conn_csv, out):
    """v1412 (proofread, newest public static release, gs://mat_dbs/public/minnie65_phase3_v1/v1412/):
    allen_v1_column_types_slanted_ref_merged.csv.gz (fine cell types of the column) and the rows of
    connections_with_nuclei.csv.gz whose pre and post nucleus ids are both column cells (pre_root, post_root, n_syn,
    sum_size, pre_nuc, post_nuc). Excitatory layer from the type name; inhibitory layer from soma depth."""
    import gzip
    from synth.microns_wiring import LAYER_EDGES
    rows = [r for r in csv.reader(gzip.open(types_gz, "rt")) if r[2] != "aibs_coarse_unclear"]
    idx = {r[1]: i for i, r in enumerate(rows)}
    y = np.array([float(r[8]) * 4 / 1000 for r in rows], np.float32)
    pops, exc = [], []
    for r, yy in zip(rows, y):
        t = r[3]
        if r[2] == "aibs_coarse_excitatory":
            lay = E_LAYER.get(t) or ("L23", "L4", "L5", "L6")[int(np.searchsorted(LAYER_EDGES, yy))]
            pops.append(lay + "E"); exc.append(True)
        else:
            lay = ("L23", "L4", "L5", "L6")[int(np.searchsorted(LAYER_EDGES, yy))]
            pops.append(lay + I_CLASS.get(t, "N")); exc.append(False)
    pre, post, cnt, size = [], [], [], []
    for r in csv.reader(open(conn_csv)):
        a, b = idx[r[4]], idx[r[5]]
        if a != b:
            pre.append(a); post.append(b); cnt.append(int(r[2])); size.append(float(r[3]))
    np.savez_compressed(out, y_um=y, exc=np.array(exc), pop=np.array(pops), cell_type=np.array([r[3] for r in rows]),
                        nuc=np.array([int(r[1]) for r in rows], np.int64), pre=np.array(pre), post=np.array(post),
                        count=np.array(cnt, np.int32), size=np.array(size, np.float32), version="v1412")
    print(f"{len(rows)} neurons, {sum(cnt)} synapses, {len(pre)} connected pairs, density {len(pre) / len(rows) ** 2:.4f}")


if __name__ == "__main__":
    sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", ".."))
    {"cells": cells, "pack": pack, "pack1412": pack1412}[sys.argv[1]](*sys.argv[2:])
