#!/usr/bin/env python3
"""Stage 104: the full-scale column on a GPU simulator (GeNN).

The same synthesized column that Brian2 runs (synth.build.synthesize, preset human_h01: 8 populations,
L2/3, L4, L5, L6 x excitatory / inhibitory, current-based leaky integrate-and-fire, exponential synapses,
Poisson background), written for GeNN (Knight & Nowotny 2018), which runs the full-scale cortical
microcircuit on one GPU.

    python scripts/genn_column.py --scale 0.05 --compare        # small column: GeNN vs Brian2, same wiring
    python scripts/genn_column.py --scale 1.0 --backend cuda    # full scale (32,500 neurons, ~130 M synapses)

Model, matching synth/network.py (cuba branch):
    dV/dt = (E_L - V)/tau_m + (I_syn + I_dc)/C_m, refractory t_ref, reset V_reset
    each synapse adds its weight (pA) to an exponentially decaying I_syn (tau_syn) after its own delay
    external drive: K_ext Poisson fibres at bg_rate per neuron, weight w_ext, same synapse time constant
GeNN's exponential synapses spread each input over a time step so that its total charge (w x tau) is the
same as Brian2's; delays are rounded to whole time steps.
"""
import argparse, json, os, sys, time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from synth import PRESETS                       # noqa: E402
from synth.build import synthesize              # noqa: E402

OUT = os.path.join(ROOT, "results", "genn")


def build_genn(col, dt=0.1, backend="single_threaded_cpu", seed=0, name="column"):
    from pygenn import GeNNModel, init_postsynaptic, init_weight_update, init_var
    nrn = col.neuron
    model = GeNNModel("float", name, backend=backend)
    model.dt = dt
    model.seed = seed + 1
    pops = col.pops; P = len(pops)
    tau_m = np.asarray(nrn.get("tau_m_pop", [nrn["tau_m"]] * P), float)
    C_m = np.asarray(nrn.get("C_m_pop", [nrn["C_m"]] * P), float)
    V_th = np.asarray(nrn.get("V_th_pop", [nrn["V_th"]] * P), float)
    E_L = np.asarray(nrn.get("E_L_pop", [nrn["E_L"]] * P), float)
    V0m = np.asarray(nrn.get("V0_mean", E_L), float); V0s = np.asarray(nrn.get("V0_std", [4.0] * P), float)
    groups = []
    for k, p in enumerate(pops):
        n = int(col.n_per_pop[k])
        g = model.add_neuron_population(p, n, "LIF",
            dict(C=C_m[k] / 1000.0, TauM=tau_m[k], Vrest=E_L[k], Vreset=float(nrn.get("V_reset", E_L[k])),
                 Vthresh=V_th[k], Ioffset=float(col.DC_pA[k]) / 1000.0, TauRefrac=float(nrn["t_ref"])),
            dict(V=init_var("Normal", dict(mean=V0m[k], sd=V0s[k])), RefracTime=0.0))
        g.spike_recording_enabled = True
        model.add_current_source(f"ext_{p}", "PoissonExp", g,
            dict(weight=col.w_ext_pA / 1000.0, tauSyn=float(nrn["tau_syn"]), rate=float(col.K_ext[k] * col.bg_rate)),
            dict(current=0.0))
        groups.append(g)
    # global neuron index -> (population, index inside it)
    pop_of = np.asarray(col.pop_of); local = np.zeros(len(pop_of), np.int64)
    for k in range(P):
        idx = np.nonzero(pop_of == k)[0]; local[idx] = np.arange(len(idx))
    d_steps = np.maximum(1, np.rint(col.delay_ms / dt).astype(np.int64)) - int(os.environ.get("GENN_DSHIFT", 0))     # whole steps (checked: no extra step needed to match Brian2)
    max_d = int(d_steps.max()) + 1
    sp, tp = pop_of[col.pre], pop_of[col.post]
    n_syn = 0
    for a in range(P):
        for b in range(P):
            m = np.nonzero((sp == a) & (tp == b))[0]
            if not len(m): continue
            w = (col.weight_pA[m] / 1000.0).astype(np.float32); d = d_steps[m].astype(np.float32)
            sg = model.add_synapse_population(f"{pops[a]}_{pops[b]}", "SPARSE", groups[a], groups[b],
                init_weight_update("StaticPulseDendriticDelay", {}, dict(g=w, d=d)),     # in the same order as the connections
                init_postsynaptic("ExpCurr", dict(tau=float(nrn["tau_syn"]))))
            sg.max_dendritic_delay_timesteps = max_d
            sg.set_sparse_connections(local[col.pre[m]], local[col.post[m]])
            n_syn += len(m)
    return model, groups, n_syn


def run_genn(col, t_ms=1000.0, dt=0.1, backend="single_threaded_cpu", seed=0):
    t0 = time.time()
    model, groups, n_syn = build_genn(col, dt, backend, seed)
    model.build(); steps = int(round(t_ms / dt)); model.load(num_recording_timesteps=steps)
    t_build = time.time() - t0; t1 = time.time()
    while model.timestep < steps: model.step_time()
    t_sim = time.time() - t1
    model.pull_recording_buffers_from_device()
    rates = {}
    for k, g in enumerate(groups):
        st, ids = g.spike_recording_data[0]
        rates[col.pops[k]] = len(st) / (g.num_neurons * t_ms / 1000.0)
    return dict(rates=rates, build_s=round(t_build, 1), sim_s=round(t_sim, 1), synapses=n_syn)


def run_brian(col, t_ms=1000.0, seed=0):
    from synth.simulate import simulate
    r = simulate(col, t_sim_ms=t_ms, seed=seed, verbose=False)
    rates = {}
    for k, p in enumerate(col.pops):
        rates[p] = float(np.sum(r["pop_of"][r["spike_i"]] == k)) / (col.n_per_pop[k] * t_ms / 1000.0)
    return dict(rates=rates, sim_s=round(r["wall_s"], 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scale", type=float, default=0.05); ap.add_argument("--t", type=float, default=1000.0)
    ap.add_argument("--backend", default="single_threaded_cpu"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", action="store_true"); ap.add_argument("--warm", type=float, default=200.0)
    a = ap.parse_args()
    col = synthesize(PRESETS["human_h01"](), N_scaling=a.scale, K_scaling=1.0, seed=a.seed)
    print(f"column at {a.scale:g} of full size: {col.N:,} neurons, {col.S:,} synapses", flush=True)
    out = dict(scale=a.scale, neurons=int(col.N), synapses=int(col.S), t_ms=a.t, backend=a.backend)
    out["genn"] = run_genn(col, a.t, backend=a.backend, seed=a.seed); print("GeNN:", out["genn"], flush=True)
    if a.compare:
        out["brian2"] = run_brian(col, a.t, seed=a.seed); print("Brian2:", out["brian2"], flush=True)
        g, b = out["genn"]["rates"], out["brian2"]["rates"]
        out["abs_diff_hz"] = {p: round(abs(g[p] - b[p]), 2) for p in g}
        out["mean_abs_diff_hz"] = round(float(np.mean(list(out["abs_diff_hz"].values()))), 2)
        print("mean |GeNN - Brian2| rate difference:", out["mean_abs_diff_hz"], "Hz", flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"column_scale{a.scale:g}_{a.backend}_s{a.seed}.json")
    json.dump(out, open(path, "w"), indent=1); print("->", path)


if __name__ == "__main__":
    main()
