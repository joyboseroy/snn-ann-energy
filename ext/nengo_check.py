"""The converted MLP (seed 0) on the Nengo-Loihi emulator, which reproduces the fixed-point weights,
fixed-point neuron states and neuron rule of Intel's first Loihi chip in software.

Network: the two spiking hidden layers (256 units each) are on the emulated chip. The first layer's
input current of each image is set as a constant neuron bias; the readout weights are applied to the
recorded spikes of the second layer outside the emulator. For comparison the same weights are run
(a) with the neuron used in the study (reset by subtraction, membrane may go negative) and (b) in
floating point with the emulated neuron rule (reset to zero, membrane kept non-negative).

Usage: python nengo_check.py --weights ../ann_mlp_seed0.pt --images 100 --out res_nengo.json
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import torch
import nengo
import nengo_loihi
import vision


class _Numpy1Copy:
    """nengo-loihi 1.1.0 was written for NumPy 1, where np.array(copy=False) copied when it had to.
    NumPy 2 raises instead. Inside nengo-loihi's modules only, restore the old meaning."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def array(*args, **kwargs):
        if kwargs.get("copy", True) is False:
            kwargs["copy"] = None
        return np.array(*args, **kwargs)


for _name, _mod in list(sys.modules.items()):
    if _name.startswith("nengo_loihi") and getattr(_mod, "np", None) is np:
        _mod.np = _Numpy1Copy()

TS = (8, 16, 32, 64, 128)


def floating(W, x, T, loihi_rule):
    """Spike counts and readout after each T in TS; one-step delay between the layers."""
    cur = x @ W[0].T
    n = len(x)
    v1, v2 = np.zeros((n, 256)), np.zeros((n, 256))
    s1 = np.zeros((n, 256))
    out, spikes, res = np.zeros((n, 10)), np.zeros(n), {}
    for t in range(1, T + 1):
        v2 = v2 + s1 @ W[1].T
        v1 = v1 + cur
        if loihi_rule:
            v1, v2 = np.maximum(v1, 0), np.maximum(v2, 0)
        s1, s2 = (v1 >= 1).astype(float), (v2 >= 1).astype(float)
        if loihi_rule:
            v1, v2 = v1 * (1 - s1), v2 * (1 - s2)
        else:
            v1, v2 = v1 - s1, v2 - s2
        out += s2 @ W[2].T
        spikes += s1.sum(1) + s2.sum(1)
        if t in TS:
            res[t] = (out.copy(), spikes.copy())
    return res


def emulate(W, cur, T):
    with nengo.Network(seed=0) as net:
        kw = dict(dimensions=1, neuron_type=nengo.SpikingRectifiedLinear(), gain=np.ones(256))
        e1 = nengo.Ensemble(256, bias=cur * 1000.0, **kw)
        e2 = nengo.Ensemble(256, bias=np.zeros(256), **kw)
        nengo.Connection(e1.neurons, e2.neurons, transform=W[1], synapse=None)
        p1 = nengo.Probe(e1.neurons)
        p2 = nengo.Probe(e2.neurons)
    with nengo_loihi.Simulator(net, target="sim", progress_bar=False) as sim:
        sim.run_steps(T)
        s1 = (sim.data[p1] > 0).astype(float)
        s2 = (sim.data[p2] > 0).astype(float)
    return s1, s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    W = [w.double().numpy() for w in torch.load(a.weights, weights_only=True)["W"]]
    _, _, te = vision.load()
    pick = np.arange(0, len(te[0]), len(te[0]) // a.images)[: a.images]
    x, y = te[0][pick].double().numpy(), te[1][pick].numpy()
    ours = floating(W, x, max(TS), False)
    rule = floating(W, x, max(TS), True)
    cur = x @ W[0].T
    acc = {t: 0 for t in TS}
    agree = {t: 0 for t in TS}
    spikes = {t: 0.0 for t in TS}
    for k in range(len(x)):
        s1, s2 = emulate(W, cur[k], max(TS))
        for t in TS:
            out = s2[:t].sum(0) @ W[2].T
            acc[t] += int(out.argmax() == y[k])
            agree[t] += int(out.argmax() == ours[t][0][k].argmax())
            spikes[t] += s1[:t].sum() + s2[:t].sum()
        if k % 20 == 0:
            print("image", k, flush=True)
    n = len(x)
    res = {"images": n, "rows": [
        {"T": t, "emulator_acc": acc[t] / n, "emulator_spikes": spikes[t] / n, "emulator_agrees_with_ours": agree[t],
         "ours_acc": float((ours[t][0].argmax(1) == y).mean()), "ours_spikes": float(ours[t][1].mean()),
         "float_loihi_rule_acc": float((rule[t][0].argmax(1) == y).mean()),
         "float_loihi_rule_spikes": float(rule[t][1].mean())} for t in TS]}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
