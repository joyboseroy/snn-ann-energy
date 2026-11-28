"""Leaner image pairs, and operation counts measured on 8-bit versions.

For each seed and architecture the same magnitude pruning is applied to the non-spiking and the
spiking networks: in every weight layer the smallest fraction p of weights is set to zero and the
network is trained for 10 more epochs with those weights held at zero. For each network we keep the
largest p whose validation accuracy is within one point of the dense non-spiking network's (p = 0
if none is). Converted networks are made from the pruned non-spiking network.

Work counts only connections with a non-zero weight and a non-zero input, on networks rounded to
8 bits (see quant8.py). Networks are retrained with the same random numbers as vision.py.

Usage: python lean.py --seed 0 --out res_lean_0.json
"""
import argparse, copy, json
import torch
import torch.nn as nn
import torch.nn.functional as F
import vision
from quant8 import qweight, qact, quantise_weights

LEVELS = [0.5, 0.7, 0.8, 0.9, 0.95]
MARGIN = 0.01


def fanout_ops(layer, x):
    """Connections with a non-zero weight and a non-zero input, summed over the batch."""
    nz = (x != 0).to(x.dtype)
    used = (layer.weight != 0).to(x.dtype)
    if isinstance(layer, nn.Linear):
        return (nz.sum(0) * used.sum(0)).sum().item()
    return F.conv2d(nz, used, stride=layer.stride, padding=layer.padding).sum().item()


DENSE = vision.fanout_ops           # every connection with a non-zero input, zero weights included


def both(fn):
    """Run a counting function twice: skipping zero weights ('work') and not ('work_all')."""
    out = {}
    for key, f in (("work", fanout_ops), ("work_all", DENSE)):
        vision.fanout_ops = f
        out[key] = fn()
    vision.fanout_ops = fanout_ops
    return out


def prune(model, p):
    masks = []
    with torch.no_grad():
        for l in model.L:
            w = l.weight
            k = int(p * w.numel())
            m = torch.ones(w.numel())
            m[w.abs().flatten().argsort()[:k]] = 0
            m = m.view_as(w)
            w *= m
            masks.append(m)
    return masks


def finetune(model, masks, tr, va, seed, epochs=10, lr=1e-3):
    g = torch.Generator().manual_seed(seed + 500)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = -1, None
    for _ in range(epochs):
        for b in torch.randperm(len(tr[0]), generator=g).split(64):
            opt.zero_grad()
            kw = {"gen": g} if isinstance(model, vision.SNN) else {}
            F.cross_entropy(model(tr[0][b], **kw), tr[1][b]).backward()
            opt.step()
            with torch.no_grad():
                for l, m in zip(model.L, masks):
                    l.weight *= m
        sch.step()
        a = vision.accuracy(model, va)
        if a >= best:
            best, state = a, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


def measure_trained(model, te):
    """Accuracy and work of the 8-bit version of a network."""
    m = copy.deepcopy(model)
    quantise_weights(m)
    if isinstance(m, vision.ANN):
        for l in m.L:
            l.register_forward_pre_hook(lambda mod, x: (qact(x[0]),))
        # count on the same rounded inputs that the layers receive
        x = te[0]
        if m.kind == "cnn":
            x = x.view(-1, 1, 28, 28)

        def run():
            total = 0.0
            with torch.no_grad():
                for b in torch.arange(len(x)).split(200):
                    z = x[b]
                    for i, l in enumerate(m.L):
                        if isinstance(l, nn.Linear):
                            z = z.flatten(1)
                        total += vision.fanout_ops(l, qact(z))
                        z = l(z)
                        if i < len(m.L) - 1:
                            z = F.relu(z)
            return total / len(x)

        return {"acc8": vision.accuracy(m, te), **both(run), "updates": 0.0}
    up = {}

    def run():
        c = vision.count(m, te)
        up["updates"] = c["updates"]
        return c["sops"] + c["analog_macs"]

    return {"acc8": vision.accuracy(m, te), **both(run), **up}


def converted_on_test(kind, Ws, T, te):
    info = {}

    def run():
        r = vision.run_converted(kind, Ws, te, [T])[0]
        info.update(acc8=r["acc"], updates=r["updates"])
        return r["sops"] + r["analog_macs"]

    return {**both(run), **info}


def measure_converted(kind, ann, tr, va, te):
    Ws = [qweight(w) for w in vision.normalise(ann, tr)]
    Ts = [4, 8, 16, 32, 64, 128]
    val = vision.run_converted(kind, Ws, va, Ts)
    return Ws, {r["T"]: r["acc"] for r in val}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seed = a.seed
    tr, va, te = vision.load()
    ref = json.load(open(f"res_vision_{seed}.json"))["runs"]
    summary = json.load(open("out/summary.json"))["vision"]
    vision.fanout_ops = fanout_ops
    res = []
    for kind in ("mlp", "cnn"):
        ann_ref = [r for r in ref if r["arch"] == kind and r["model"] == "ann"][0]
        chosen = {e["method"]: [p for p in e["per"] if p["seed"] == seed][0]
                  for e in summary if e["arch"] == kind}
        floor = ann_ref["val"] - MARGIN - 1e-9
        for method in ("ann", "rate", "direct"):
            torch.manual_seed(seed)
            if method == "ann":
                model = vision.ANN(kind)
                T = None
            else:
                T = chosen[method]["T"]
                model = vision.SNN(kind, T, method)
            vision.train(model, tr, va, 20, seed, 1e-3)
            want = ann_ref["acc"] if method == "ann" else chosen[method]["acc"]
            assert abs(vision.accuracy(model, te) - want) < 1e-6, (seed, kind, method)
            versions = {0.0: (model, None)}
            for p in LEVELS:
                torch.manual_seed(seed)
                m = copy.deepcopy(model)
                masks = prune(m, p)
                v = finetune(m, masks, tr, va, seed)
                versions[p] = (m, v)
            met = [p for p in LEVELS if versions[p][1] >= floor]
            best = max(met) if met else 0.0
            for p in sorted({0.0, best}):
                m = versions[p][0]
                r = {"seed": seed, "arch": kind, "method": method, "T": T, "p": p, "lean": p == best,
                     "acc": vision.accuracy(m, te), **measure_trained(m, te)}
                res.append(r); print(r, flush=True)
            print("validation by level", kind, method, {p: round(v[1], 4) for p, v in versions.items() if p},
                  "floor", round(floor, 4), flush=True)
            if method != "ann":
                continue
            # converted networks from the dense and from the pruned non-spiking networks
            cand = []
            for p in [0.0] + LEVELS:
                Ws, val = measure_converted(kind, versions[p][0], tr, va, te)
                ok = [T for T in sorted(val) if val[T] >= floor]
                if p == 0.0:
                    T0 = chosen["converted"]["T"]
                    r = {"seed": seed, "arch": kind, "method": "converted", "T": T0, "p": 0.0, "lean": False,
                         "acc": None, **converted_on_test(kind, Ws, T0, te)}
                    res.append(r); print(r, flush=True)
                if ok:
                    cand.append((p, ok[0], Ws))
            # lean converted network: the allowed (p, T) pair with the least work on validation images
            if cand:
                scored = []
                for p, T, Ws in cand:
                    rv = vision.run_converted(kind, Ws, va, [T])[0]
                    scored.append((rv["sops"] + rv["analog_macs"], p, T, Ws))
                _, p, T, Ws = min(scored, key=lambda s: s[0])
                r = {"seed": seed, "arch": kind, "method": "converted", "T": T, "p": p, "lean": True,
                     "acc": None, **converted_on_test(kind, Ws, T, te)}
                res.append(r); print(r, flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
