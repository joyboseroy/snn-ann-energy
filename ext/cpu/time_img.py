"""Image pairs with the learning rate chosen on validation images for both sides, then timed.

  python time_img.py --lib vec --rep 0 --out res_img_lr_vec_0.json      (--lib sc for the scalar build)

Candidates are the networks of ../../cpu/models.pkl (learning rate 0.001) and those written by
../retune_img.py (0.003 and 0.01). All choices use 8-bit networks on validation images.
"""
import argparse, glob, json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", "../..", "../../cpu"):
    sys.path.insert(0, os.path.join(HERE, p))
import numpy as np
import torch
import bench, vision, retune_img
from bench import ANN_INT, SNN_DIRECT, SNN_RATE, DENSE

LRS = (0.001, 0.003, 0.01)
ORDER = {"mlp": ["w0", "w1", "w2", "w3", "w4", "full"], "cnn": ["w0", "w1", "w2", "w3", "full"]}


def rate_spikes(d, T):
    g = torch.Generator().manual_seed(99)
    x = d[0]
    return np.ascontiguousarray(np.stack(
        [(torch.rand(x.shape, generator=g) < x).numpy().astype(np.uint8) for _ in range(T)], 1))


def candidates(tr, va, te):
    out = []
    for m in pickle.load(open(os.path.join(HERE, "../../cpu/models.pkl"), "rb")):
        if m["arch"] not in ORDER or m["method"] == "converted":
            continue
        if m["method"] == "ann":
            out.append(dict(m, lr=0.001, side="full"))
        elif m["method"] == "small":
            out.append(dict(m, lr=0.001, side=f"w{m['rank']}"))
        else:
            out.append(dict(m, lr=0.001, side=m["method"]))
    for f in sorted(glob.glob(os.path.join(HERE, "../runs/rt_*.json"))):
        r = json.load(open(f))
        sd = torch.load(f.replace(".json", ".pt"))
        kind, side = r["kind"], r["side"]
        W = [sd[f"L.{i}.weight"].numpy().copy() for i in range(4 if kind == "cnn" else 3)]
        d = dict(arch=kind, seed=r["seed"], type="ff", ops=bench.ff_ops(kind, W), lr=r["lr"])
        if side == "full" or side.startswith("w"):
            net = retune_img.conventional(kind, side)
            net.load_state_dict(sd)
            x, inv = tr[0][:1000], []
            with torch.no_grad():
                if kind == "cnn":
                    x = x.view(-1, 1, 28, 28)
                for l in net.L[:-1]:
                    x = torch.relu(vision.apply(l, x))
                    inv.append(255 / x.max().item())
            d.update(method="ann" if side == "full" else "small", side=side, mode=ANN_INT, T=1,
                     inv=inv + [1], params=sum(w.size for w in W))
        else:
            coding = side.rstrip("0123456789")
            T = int(side[len(coding):])
            d.update(method=coding, side=coding, T=T, mode=SNN_RATE if coding == "rate" else SNN_DIRECT)
            if coding == "rate":
                d["rate"] = {"val": rate_spikes(va, T), "test": rate_spikes(te, T)}
        out.append(d)
    return out


def select(lib, cands):
    for m in cands:
        n = len(m["ops"])
        m["val_c"] = lib.run(m, "val", 500, [DENSE] * n)["acc"]
    best = lambda cs: max(cs, key=lambda c: (c["val_c"], -c["lr"]))
    picks = []
    for arch in ORDER:
        for seed in (0, 1, 2):
            here = [m for m in cands if m["arch"] == arch and m["seed"] == seed]
            conv = {s: best([m for m in here if m["side"] == s]) for s in ORDER[arch]}
            ref = conv["full"]["val_c"]
            for coding in ("rate", "direct"):
                sp = [m for m in here if m["side"] == coding]
                ok = [m for m in sp if m["val_c"] >= ref - 0.01 - 1e-9]
                met = bool(ok)
                if ok:
                    T = min(m["T"] for m in ok)
                    s = best([m for m in ok if m["T"] == T])
                else:
                    s = best(sp)
                eq = [conv[w] for w in ORDER[arch] if conv[w]["val_c"] >= s["val_c"] - 1e-9]
                picks.append(dict(arch=arch, seed=seed, coding=coding, met=met, spk=s, same=conv["full"],
                                  equal=eq[0] if eq else None))
    return picks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True); ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    tr, va, te = bench.load_data()
    lib = bench.Lib(a.lib)
    cands = candidates(tr, va, te)
    picks = select(lib, cands)
    os.sched_setaffinity(0, {0})
    rng = np.random.default_rng(a.rep)
    nimg = 300 if a.lib == "vec" else 100
    res = {"lib": a.lib, "pairs": []}
    for arch in ORDER:
        mine = [p for p in picks if p["arch"] == arch]
        uniq = {}
        for p in mine:
            for k in ("spk", "same", "equal"):
                if p[k] is not None:
                    uniq[id(p[k])] = p[k]
        ms = list(uniq.values())
        for m in ms:
            m["kern"] = bench.choose(lib, m)
            m["counts"] = lib.run(m, "test", 1000, m["kern"], count=True)
        times = bench.timed(lib, [dict(m=m, kern=m["kern"], n=nimg) for m in ms], 21, rng)
        t = {id(m): x["ns"] for m, x in zip(ms, times)}
        for p in mine:
            def info(m):
                return None if m is None else dict(side=m["side"], lr=m["lr"], T=m["T"], val=m["val_c"],
                    acc=m["counts"]["acc"], sops=m["counts"]["sops"], analog=m["counts"]["analog"],
                    M=bench.dense_macs(m) if m["method"] in ("ann", "small") else None, ns=t[id(m)])
            r = dict(arch=arch, seed=p["seed"], coding=p["coding"], met=p["met"],
                     spk=info(p["spk"]), same=info(p["same"]), equal=info(p["equal"]))
            r["ratio_same"] = r["spk"]["ns"] / r["same"]["ns"]
            r["ratio_equal"] = None if p["equal"] is None else r["spk"]["ns"] / r["equal"]["ns"]
            res["pairs"].append(r)
        print("timed", arch, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
