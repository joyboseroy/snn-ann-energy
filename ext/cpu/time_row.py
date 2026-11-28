"""Time the row-by-row digit networks with learned-decay units on one processor core, with the same
kernels and protocol as cpu/bench.py.

Needs libvec.so and libsc.so built here from kern_row.c (build.sh), cpu/models.pkl, and the
the weights ../runs/row_learn_s{0,1,2}.pt (neurons.py), ../runs/convn_H*_s*.pt (conv_row_lr.py) and
../runs/leaky_H*_mix_s*.pt (conv_leaky.py).

Usage: python time_row.py --lib vec --rep 0 --out res_row_learn_vec_0.json
"""
import argparse, ctypes as C, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.dirname(HERE)
CPU = os.path.join(EXT, "..", "cpu")
sys.path[:0] = [EXT, os.path.join(EXT, ".."), CPU]
import numpy as np
import torch
import bench, neurons, vision, rowrnn, conv_leaky, glob
from quant8 import qweight

SEEDS = (0, 1, 2)


class Lib(bench.Lib):
    def __init__(self, name):
        self.name = name
        L = C.CDLL(os.path.join(HERE, f"lib{name}.so"))
        L.rec_run.restype = C.c_double
        i, f, p = C.c_int, C.c_float, C.c_void_p
        L.rec_run.argtypes = [p, i, i, i, f, i, p, p, p, p, i, p, p]
        L.set_neurons.argtypes = [p, p]
        self.L = L

    def run(self, m, split, n, kern, **kw):
        if "betav" in m:
            self.L.set_neurons(m["betav"].ctypes.data, m["thv"].ctypes.data)
        else:
            self.L.set_neurons(None, None)
        return super().run(m, split, n, kern, **kw)


def learned_model(seed, te):
    sd = torch.load(os.path.join(EXT, "runs", f"row_learn_s{seed}.pt"))
    run = json.load(open(os.path.join(EXT, "runs", f"row_learn_s{seed}.json")))
    g = lambda n: sd[n].numpy().copy()
    ops = [bench.opdict(g("inp.weight")), bench.opdict(g("rec.weight")), bench.opdict(g("out.weight"))]
    beta, th = np.zeros(bench.BUF, np.float32), np.ones(bench.BUF, np.float32)
    beta[:256] = torch.sigmoid(sd["beta"]).numpy()
    th[:256] = sd["th"].numpy()
    net = neurons.RowNet("lif_learn")
    net.load_state_dict(sd)
    assert abs(neurons.accuracy(net, te) - run["acc"]) < 1e-6
    with torch.no_grad():                       # the same 8-bit weights in Python, as a reference
        for l in (net.inp, net.rec, net.out):
            l.weight.copy_(qweight(l.weight))
        rec = dict(sops=0.0, analog=0.0, spikes=0.0, slots=0.0)
        net(te[0], record=rec)
    return dict(arch="rnn", seed=seed, type="rec", lstm=0, ops=ops, method="learned", mode=bench.SNN_DIRECT, T=1,
                betav=bench.aligned(beta), thv=bench.aligned(th), float_acc=run["acc"],
                ref_acc=neurons.accuracy(net, te), ref_sops=rec["sops"] / len(te[0]))


def conv_model(kind, H, seed, te):
    """A conventional network trained for this comparison: "plain" tanh or "leaky" tanh (form mix)."""
    stem = os.path.join(EXT, "runs", f"{'convn' if kind == 'plain' else 'leaky'}_H{H}" +
                        ("" if kind == "plain" else "_mix") + f"_s{seed}")
    sd = torch.load(stem + ".pt")
    run = json.load(open(stem + ".json"))
    g = lambda n: sd[n].numpy().copy()
    ops = [bench.opdict(g("inp.weight")), bench.opdict(g("rec.weight")), bench.opdict(g("out.weight"))]
    d = dict(arch="rnn", seed=seed, type="rec", lstm=0, ops=ops, method="conv", mode=bench.ANN_INT, T=1,
             width=H, kind=kind, lr=run["lr"])
    if kind == "plain":
        net = small_ann_net(H)
        net.load_state_dict(sd)
        acc = rowrnn.acc(net, te)
    else:
        net = conv_leaky.Leaky(H, "mix")
        net.load_state_dict(sd)
        acc = rowrnn.acc(net, te)
        beta, gain = np.zeros(bench.BUF, np.float32), np.ones(bench.BUF, np.float32)
        beta[:H] = torch.sigmoid(sd["beta"]).numpy()
        gain[:H] = 1 - beta[:H]
        d.update(betav=bench.aligned(beta), thv=bench.aligned(gain))
    assert abs(acc - run["acc"]) < 1e-6
    d["ref_acc"] = acc
    return d


def small_ann_net(H):
    import torch.nn as nn
    net = rowrnn.RowNet("rnn", False)
    net.H = H
    net.inp, net.rec = nn.Linear(28, H, bias=False), nn.Linear(H, H, bias=False)
    net.out = nn.Linear(H, 10, bias=False)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True, choices=["vec", "sc"])
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    tr, va, te = bench.load_data()
    old = pickle.load(open(os.path.join(CPU, "models.pkl"), "rb"))
    old = [m for m in old if m["arch"] == "rnn" and m["method"] in ("ann", "direct", "small")]
    models = old + [learned_model(s, te) for s in SEEDS]
    models += [conv_model(k, H, s, te) for k in ("plain", "leaky") for H in (64, 96, 128, 192) for s in SEEDS]
    lib = Lib(a.lib)
    os.sched_setaffinity(0, {0})
    rng = np.random.default_rng(a.rep)
    nimg = 300 if a.lib == "vec" else 100
    for m in models:
        m["kern"] = bench.choose(lib, m)
        ref = lib.run(m, "test", 1000, [bench.DENSE] * 3, count=True)
        r = lib.run(m, "test", 1000, m["kern"], count=True)
        assert r["acc"] == ref["acc"] and abs(r["sops"] - ref["sops"]) < 1e-6
        assert abs(ref["acc"] - m["ref_acc"]) < 0.011, (m["method"], m["seed"], ref["acc"], m["ref_acc"])
        m["counts"] = ref
        m["val_c"] = lib.run(m, "val", 500, m["kern"])["acc"]
    # every conventional network, every seed: (kind, width, learning rate)
    for m in models:
        if m["method"] in ("small", "ann"):
            m.update(kind="plain", width=m.get("width", 256), lr=0.003)
    convs = [m for m in models if m["method"] in ("small", "ann", "conv")]
    key = lambda m: (m["kind"], m["width"], m["lr"])
    out = {"lib": a.lib, "rep": a.rep, "configs": [], "seeds": []}
    for k in sorted({key(m) for m in convs}):
        R = [m for m in convs if key(m) == k]
        out["configs"].append({"kind": k[0], "width": k[1], "lr": k[2], "M": bench.dense_macs(R[0]),
                               "val": float(np.mean([m["val_c"] for m in R])),
                               "acc": float(np.mean([m["counts"]["acc"] for m in R])), "seeds": len(R)})
    # time every spiking network and every conventional one together, seed by seed, in random order
    for s in SEEDS:
        nets = [m for m in models if m["seed"] == s]
        times = bench.timed(lib, [dict(m=m, kern=m["kern"], n=nimg) for m in nets], 15, rng)
        entry = {"seed": s, "nets": []}
        for m, t in zip(nets, times):
            e = {"method": m["method"], "kind": m.get("kind"), "width": m.get("width", 256), "lr": m.get("lr"),
                 "M": bench.dense_macs(m), "ns": t["ns"], "val": m["val_c"], "acc": m["counts"]["acc"]}
            if m["mode"] == bench.SNN_DIRECT:
                e.update(sops=m["counts"]["sops"], analog=m["counts"]["analog"], ref_sops=m.get("ref_sops"))
            entry["nets"].append(e)
        out["seeds"].append(entry)
        print(json.dumps(entry), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
