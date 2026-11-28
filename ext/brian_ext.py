"""Cross-checks in Brian 2.

lif  : a trained leaky integrate-and-fire MLP (direct coding), spike counts per hidden neuron and the
       output sums, Brian 2 against a double-precision PyTorch loop with the same weights.
izh  : the same for a trained Izhikevich MLP.
stdp : the STDP learning rule of stdp.py on a small network (20 units, 30 images), Brian 2 against the
       NumPy code on identical input spikes: spikes per unit and image, and the final weights.

Usage: python brian_ext.py lif --weights snn_mlp_T4_seed0.pt --T 4 --out res_brian_lif.json
       python brian_ext.py izh --weights runs/img_mlp_izh_T8_s0.pt --T 8 --out res_brian_izh.json
       python brian_ext.py stdp --out res_brian_stdp.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
import torch
from brian2 import (Network, NeuronGroup, Synapses, SpikeMonitor, SpikeGeneratorGroup, NetworkOperation,
                    defaultclock, ms, prefs)
import vision, neurons, stdp

prefs.codegen.target = "numpy"
SCHEDULE = ["start", "groups", "up1", "th1", "rs1", "syn1", "up2", "th2", "rs2", "syn2", "end"]


def reference(W, gains, x, T, kind):
    """Double-precision loop. Returns spike counts of both hidden layers and the output sums."""
    n = len(x)
    cur = x @ W[0].T
    out = torch.zeros(n, 10, dtype=torch.float64)
    counts = [torch.zeros(n, 256, dtype=torch.float64) for _ in range(2)]
    if kind == "lif":
        v = [torch.zeros(n, 256, dtype=torch.float64) for _ in range(2)]
    else:
        v = [torch.full((n, 256), neurons.C, dtype=torch.float64) for _ in range(2)]
        u = [torch.full((n, 256), neurons.B * neurons.C, dtype=torch.float64) for _ in range(2)]
    for _ in range(T):
        z = cur
        for l in range(2):
            if kind == "lif":
                v[l] = 0.9 * v[l] + z
                s = (v[l] - 1.0 >= 0).double()
                v[l] = v[l] - s
            else:
                v[l], u[l], s = neurons.izh_step(v[l], u[l], gains[l] * z, 30.0)
            counts[l] += s
            z = s @ W[l + 1].T
        out += z
    return counts[0].numpy(), counts[1].numpy(), (out / T).numpy()


def brian_net(W, gains, kind):
    defaultclock.dt = 1 * ms
    if kind == "lif":
        eqs = "v : 1\nI : 1"
        update, threshold, reset = "v = 0.9*v + I", "v - 1.0 >= 0", "v -= 1"
    else:
        eqs = "v : 1\nu : 1\nI : 1\nvn : 1\ng : 1 (shared)"
        update = """vn = v + (0.04*v**2 + 5*v + 140 - u + g*I)
                    u = u + a*(b*v - u)
                    v = clip(vn, -100.0, inf)"""
        threshold, reset = f"v >= {neurons.VPEAK}", "v = c\nu += d"
    ns = dict(a=neurons.A, b=neurons.B, c=neurons.C, d=neurons.D)
    groups = []
    for i in (1, 2):
        grp = NeuronGroup(256, eqs, threshold=threshold, reset=reset, method="euler", name=f"hidden{i}", namespace=ns)
        grp.thresholder["spike"].when = f"th{i}"
        grp.resetter["spike"].when = f"rs{i}"
        groups.append(grp)
    g1, g2 = groups
    g3 = NeuronGroup(10, "v : 1", name="readout")
    ops = [g1.run_regularly(update, when="up1"), g2.run_regularly(update, when="up2"),
           g2.run_regularly("I = 0", when="start")]
    syn = []
    for pre, post, w, name, when, code in ((g1, g2, W[1], "s12", "syn1", "I_post += w"),
                                           (g2, g3, W[2], "s23", "syn2", "v_post += w")):
        s = Synapses(pre, post, "w : 1", on_pre=code, name=name)
        s.connect()
        s.w = w.numpy()[np.asarray(s.j), np.asarray(s.i)]
        s.pre.when = when
        syn.append(s)
    m1, m2 = SpikeMonitor(g1, record=False, name="m1"), SpikeMonitor(g2, record=False, name="m2")
    m1.when, m2.when = "th1", "th2"
    m1.order, m2.order = 1, 1
    net = Network(g1, g2, g3, *ops, *syn, m1, m2)
    net.schedule = SCHEDULE
    if kind == "izh":
        g1.v = g2.v = neurons.C
        g1.u = g2.u = neurons.B * neurons.C
        g1.g, g2.g = gains[0], gains[1]
    return net, g1, g3, m1, m2


def forward_check(a, kind):
    sd = torch.load(a.weights, weights_only=True)
    W = [sd[f"L.{i}.weight"].double() for i in range(3)]
    gains = [float(g) for g in sd["gain"]] if kind == "izh" else None
    _, _, te = vision.load()
    pick = torch.arange(0, len(te[0]), len(te[0]) // a.images)[: a.images]
    x, y = te[0][pick].double(), te[1][pick].numpy()
    r1, r2, r3 = reference(W, gains, x, a.T, kind)
    net, g1, g3, m1, m2 = brian_net(W, gains, kind)
    net.store()
    cur = (x @ W[0].T).numpy()
    same = total = correct = correct_ref = 0
    diff, sops, sops_ref, spikes = 0.0, 0.0, 0.0, 0.0
    for k in range(len(x)):
        net.restore()
        g1.I = cur[k]
        net.run(a.T * ms)
        c1, c2 = np.array(m1.count[:]), np.array(m2.count[:])
        out = np.array(g3.v[:]) / a.T
        same += int((c1 == r1[k]).sum() + (c2 == r2[k]).sum())
        total += 512
        diff = max(diff, float(np.abs(out - r3[k]).max()))
        correct += int(out.argmax() == y[k])
        correct_ref += int(r3[k].argmax() == y[k])
        sops += c1.sum() * 256 + c2.sum() * 10
        sops_ref += r1[k].sum() * 256 + r2[k].sum() * 10
        spikes += c1.sum() + c2.sum()
    n = len(x)
    return {"check": kind, "T": a.T, "images": n, "neurons_with_equal_count": same, "neurons_compared": total,
            "max_abs_output_difference": diff, "sops_brian": sops / n, "sops_torch": sops_ref / n,
            "spikes_brian": spikes / n, "acc_brian": correct / n, "acc_torch": correct_ref / n}


def stdp_check(a, units=20, images=30, T=100, pmax=0.2):
    (trx, _), _, _ = stdp.data()
    rng = np.random.default_rng(0)
    ref = stdp.STDPNet(units, rng, eta=0.003, theta0=5.0, theta_plus=0.1, x_tar=0.2)
    ref.W = ref.W.astype(np.float64)
    ref.a = ref.a.astype(np.float64)
    W0 = ref.W.copy()
    pick = rng.permutation(len(trx))[:images]
    trains = [rng.random((T, 784)) < trx[i] * pmax for i in pick]

    # NumPy reference (stdp.STDPNet.present works unchanged in double precision, apart from v and x)
    def present(spikes):
        v = np.zeros(units)
        x = np.zeros(784)
        count = np.zeros(units, int)
        fired = set()
        for s in spikes:
            idx = np.flatnonzero(s)
            x[:] = x * stdp.TRACE
            x[idx] = 1.0
            ref.a *= stdp.ADAPT
            v *= stdp.BETA
            if len(idx):
                v += ref.W[:, idx].sum(1)
            over = v - (ref.theta0 + ref.a)
            j = int(over.argmax())
            if over[j] >= 0:
                count[j] += 1
                ref.W[j] += ref.eta * (x - ref.x_tar) * (stdp.WMAX - ref.W[j]).clip(0)
                np.clip(ref.W[j], 0.0, stdp.WMAX, out=ref.W[j])
                ref.a[j] += ref.theta_plus
                fired.add(j)
                v[:] = 0.0
        if fired:
            ref.normalise(np.fromiter(fired, int))
        return count

    ref_counts = np.stack([present(s) for s in trains])

    defaultclock.dt = 1 * ms
    ns = dict(theta0=ref.theta0, tplus=ref.theta_plus, eta=ref.eta, xtar=ref.x_tar, wmax=stdp.WMAX,
              trace=stdp.TRACE, adapt=stdp.ADAPT, leak=stdp.BETA)
    times = np.concatenate([np.nonzero(s)[0] + k * T for k, s in enumerate(trains)])
    idx = np.concatenate([np.nonzero(s)[1] for s in trains])
    inp = SpikeGeneratorGroup(784, idx, times * ms, sorted=False, name="inp")
    grp = NeuronGroup(units, "v : 1\nth_a : 1\nwin : 1", threshold="win > 0.5", reset="th_a += tplus\nwin = 0",
                      method="euler", name="units", namespace=ns)
    syn = Synapses(inp, grp, "w : 1\nx : 1", on_pre="v_post += w\nx = 1",
                   on_post="w = clip(w + eta*(x - xtar)*clip(wmax - w, 0.0, inf), 0.0, wmax)", name="plastic",
                   namespace=ns)
    syn.connect()
    i_, j_ = np.asarray(syn.i), np.asarray(syn.j)
    syn.w = W0[j_, i_]
    inhib = Synapses(grp, grp, on_pre="v_post = 0", name="inhibition")
    inhib.connect()
    decay = [syn.run_regularly("x *= trace", when="start"),
             grp.run_regularly("th_a *= adapt\nv *= leak", when="start")]

    def winner():
        over = np.array(grp.v[:]) - (ref.theta0 + np.array(grp.th_a[:]))
        j = int(over.argmax())
        if over[j] >= 0:
            grp.win[j] = 1.0

    pick_op = NetworkOperation(winner, when="winner", name="winner_take_all")
    syn.pre.when = "deliver"
    syn.post.when = "learn"
    inhib.pre.when = "inhibit"
    mon = SpikeMonitor(grp, name="mon")
    net = Network(inp, grp, syn, inhib, pick_op, mon, *decay)
    net.schedule = ["start", "groups", "thresholds", "deliver", "winner", "th", "learn", "inhibit", "resets", "end"]
    grp.thresholder["spike"].when = "th"
    grp.resetter["spike"].when = "resets"
    mon.when, mon.order = "th", 1
    counts = np.zeros((images, units), int)
    before = np.zeros(units, int)
    for k in range(images):
        net.run(T * ms)
        now = np.bincount(np.asarray(mon.i[:]), minlength=units)
        counts[k] = now - before
        before = now
        # as in stdp.py: renormalise the units that fired, then clear membrane and trace
        W = np.zeros((units, 784))
        W[j_, i_] = np.array(syn.w[:])
        fired = np.flatnonzero(counts[k])
        if len(fired):
            W[fired] *= stdp.WSUM / W[fired].sum(1, keepdims=True)
        syn.w = W[j_, i_]
        grp.v = 0
        syn.x = 0
    W = np.zeros((units, 784))
    W[j_, i_] = np.array(syn.w[:])
    return {"check": "stdp", "units": units, "images": images, "T": T,
            "image_unit_counts_equal": int((counts == ref_counts).sum()), "image_unit_counts": counts.size,
            "spikes_brian": int(counts.sum()), "spikes_numpy": int(ref_counts.sum()),
            "max_abs_weight_difference": float(np.abs(W - ref.W).max()),
            "mean_abs_weight_change": float(np.abs(ref.W - W0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["lif", "izh", "stdp"])
    ap.add_argument("--weights")
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = stdp_check(a) if a.check == "stdp" else forward_check(a, a.check)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
