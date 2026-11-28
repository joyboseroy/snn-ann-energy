"""Cross-check of the spike counts of the converted MLP with the Brian 2 simulator.

The same weights and test images are run (a) in Brian 2 and (b) in a short PyTorch loop in double
precision that follows vision.run_converted. We compare the number of spikes of every hidden neuron,
the synaptic operations per image and the potentials of the ten output neurons.

Usage: python brian_check.py --weights ann_mlp_seed0.pt --T 32 --images 100 --out res_brian.json
"""
import argparse, json
import numpy as np
import torch
from brian2 import (Network, NeuronGroup, Synapses, SpikeMonitor, defaultclock, ms, prefs)

import vision

prefs.codegen.target = "numpy"


def torch_run(W, x, T):
    cur = x @ W[0].T
    v1, v2, v3 = torch.zeros_like(cur), torch.zeros(len(x), 256).double(), torch.zeros(len(x), 10).double()
    n1, n2 = torch.zeros_like(v1), torch.zeros_like(v2)
    for _ in range(T):
        v1 = v1 + cur
        s1 = (v1 >= 1).double()
        s2 = (v2 >= 1).double()
        v2 = v2 + s1 @ W[1].T
        v3 = v3 + s2 @ W[2].T
        v1 = v1 - s1
        v2 = v2 - s2
        n1, n2 = n1 + s1, n2 + s2
    return n1.numpy(), n2.numpy(), v3.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    W = [w.double() for w in torch.load(a.weights, weights_only=True)["W"]]
    _, _, te = vision.load()
    pick = torch.arange(0, len(te[0]), len(te[0]) // a.images)[: a.images]
    x, y = te[0][pick].double(), te[1][pick]
    ref1, ref2, ref3 = torch_run(W, x, a.T)

    defaultclock.dt = 1 * ms
    eqs = "v : 1\nI : 1"
    g1 = NeuronGroup(256, eqs, threshold="v >= 1", reset="v -= 1", method="exact", name="hidden1")
    g2 = NeuronGroup(256, eqs, threshold="v >= 1", reset="v -= 1", method="exact", name="hidden2")
    g3 = NeuronGroup(10, "v : 1", name="readout")
    drive = g1.run_regularly("v += I", when="start")
    syn = []
    for pre, post, w, name in ((g1, g2, W[1], "s12"), (g2, g3, W[2], "s23")):
        s = Synapses(pre, post, "w : 1", on_pre="v_post += w", name=name)
        s.connect()
        s.w = w.numpy()[np.asarray(s.j), np.asarray(s.i)]
        syn.append(s)
    m1, m2 = SpikeMonitor(g1, record=False), SpikeMonitor(g2, record=False)
    net = Network(g1, g2, g3, drive, *syn, m1, m2)
    net.store()

    cur = (x @ W[0].T).numpy()
    same, total, diff_v, correct, correct_ref, sops, sops_ref, spikes = 0, 0, 0.0, 0, 0, 0.0, 0.0, 0.0
    for k in range(len(x)):
        net.restore()
        g1.I = cur[k]
        net.run(a.T * ms)
        c1, c2, v3 = np.array(m1.count[:]), np.array(m2.count[:]), np.array(g3.v[:])
        same += int((c1 == ref1[k]).sum() + (c2 == ref2[k]).sum())
        total += 512
        diff_v = max(diff_v, float(np.abs(v3 - ref3[k]).max()))
        correct += int(v3.argmax() == int(y[k]))
        correct_ref += int(ref3[k].argmax() == int(y[k]))
        sops += c1.sum() * 256 + c2.sum() * 10
        sops_ref += ref1[k].sum() * 256 + ref2[k].sum() * 10
        spikes += c1.sum() + c2.sum()
    n = len(x)
    res = {"T": a.T, "images": n, "neurons_with_equal_count": same, "neurons_compared": total,
           "max_abs_output_difference": diff_v, "sops_brian": sops / n, "sops_torch": sops_ref / n,
           "spikes_brian": spikes / n, "acc_brian": correct / n, "acc_torch": correct_ref / n}
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
