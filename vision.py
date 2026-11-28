"""Matched non-spiking and spiking MLP and CNN on a 5,000 image MNIST subset (bundled with mlxtend).

Every pair has the same layers, widths and connections. Only the neurons and the number of
timesteps differ. For each model we record accuracy and the operations one image needs.

Usage: python vision.py --seed 0 --out res_vision_0.json
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mlxtend.data import mnist_data

torch.set_num_threads(1)


def load():
    X, y = mnist_data()
    X = torch.tensor(X / 255.0, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.long)
    g = torch.Generator().manual_seed(1234)          # the split is the same for every seed
    tr, va, te = [], [], []
    for c in range(10):
        idx = torch.nonzero(y == c).flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        tr.append(idx[:350]); va.append(idx[350:400]); te.append(idx[400:])
    pick = lambda ids: (X[torch.cat(ids)], y[torch.cat(ids)])
    return pick(tr), pick(va), pick(te)


def layers(kind):
    if kind == "mlp":
        return nn.ModuleList([nn.Linear(784, 256, bias=False), nn.Linear(256, 256, bias=False),
                              nn.Linear(256, 10, bias=False)])
    return nn.ModuleList([nn.Conv2d(1, 16, 5, 2, 2, bias=False), nn.Conv2d(16, 32, 3, 2, 1, bias=False),
                          nn.Linear(32 * 7 * 7, 128, bias=False), nn.Linear(128, 10, bias=False)])


def apply(layer, x):
    if isinstance(layer, nn.Linear):
        x = x.flatten(1)
    return layer(x)


def fanout_ops(layer, x):
    """Number of connections used if only the non-zero entries of x are processed, summed over the batch."""
    nz = (x != 0).to(x.dtype)
    if isinstance(layer, nn.Linear):
        return nz.sum().item() * layer.out_features
    ones = torch.ones_like(layer.weight)
    return F.conv2d(nz, ones, stride=layer.stride, padding=layer.padding).sum().item()


def dense_ops(layer, x):
    return fanout_ops(layer, torch.ones_like(x)) / len(x)


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors
        return g / (1 + 5 * v.abs()) ** 2


class ANN(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind, self.L = kind, layers(kind)

    def forward(self, x, record=None):
        if self.kind == "cnn":
            x = x.view(-1, 1, 28, 28)
        for i, l in enumerate(self.L):
            if record is not None:
                record["dense"] += dense_ops(l, x if not isinstance(l, nn.Linear) else x.flatten(1))
                record["nonzero"] += fanout_ops(l, x if not isinstance(l, nn.Linear) else x.flatten(1))
            z = apply(l, x)
            if record is not None:
                record["neurons"] += z[0].numel()
            x = z if i == len(self.L) - 1 else F.relu(z)
        return x


class SNN(nn.Module):
    """Leaky integrate-and-fire layers with reset by subtraction, trained with a surrogate gradient.
    coding='direct': pixel values drive the first layer as a constant current (needs multiplications).
    coding='rate'  : each pixel emits a spike at each step with probability equal to its value."""

    def __init__(self, kind, T, coding, beta=0.9):
        super().__init__()
        self.kind, self.L, self.T, self.coding, self.beta = kind, layers(kind), T, coding, beta
        with torch.no_grad():
            for l in self.L[:-1]:
                l.weight *= 2.0

    def forward(self, x, record=None, gen=None):
        if self.kind == "cnn":
            x = x.view(-1, 1, 28, 28)
        n = len(self.L)
        v = [None] * n
        out = 0
        first = None
        for t in range(self.T):
            if self.coding == "rate":
                s = (torch.rand(x.shape, generator=gen) < x).float()
            else:
                s = x
            for i, l in enumerate(self.L):
                if i == 0 and self.coding == "direct":
                    if first is None:
                        first = apply(l, s)          # constant input: computed once and reused
                        if record is not None:
                            record["analog_macs"] += fanout_ops(l, s)
                    z = first
                else:
                    z = apply(l, s)
                    if record is not None:
                        record["sops"] += fanout_ops(l, s.flatten(1) if isinstance(l, nn.Linear) else s)
                if record is not None:
                    record["updates"] += z.numel()
                if i == n - 1:
                    out = out + z                    # readout neurons only integrate
                    break
                v[i] = z if v[i] is None else self.beta * v[i] + z
                s = Spike.apply(v[i] - 1.0)
                v[i] = v[i] - s.detach()
                if record is not None:
                    record["spikes"] += s.sum().item()
                    record["neuron_slots"] += s.numel()
        return out / self.T


def train(model, tr, va, epochs, seed, lr):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = -1, None
    for ep in range(epochs):
        perm = torch.randperm(len(tr[0]), generator=g)
        for b in perm.split(64):
            opt.zero_grad()
            kw = {"gen": g} if isinstance(model, SNN) else {}
            loss = F.cross_entropy(model(tr[0][b], **kw), tr[1][b])
            loss.backward()
            opt.step()
        sch.step()
        a = accuracy(model, va)
        if a >= best:
            best, state = a, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


@torch.no_grad()
def accuracy(model, d):
    kw = {"gen": torch.Generator().manual_seed(99)} if isinstance(model, SNN) else {}
    return (model(d[0], **kw).argmax(1) == d[1]).float().mean().item()


@torch.no_grad()
def count(model, d):
    rec = {k: 0.0 for k in ("dense", "nonzero", "neurons", "sops", "updates", "analog_macs", "spikes", "neuron_slots")}
    n = len(d[0])
    if isinstance(model, ANN):
        total = {k: 0.0 for k in rec}
        for b in torch.arange(n).split(200):
            r = {k: 0.0 for k in rec}
            model(d[0][b], record=r)
            # dense and neurons are per image already; nonzero is summed over the batch
            total["nonzero"] += r["nonzero"]
            total["dense"], total["neurons"] = r["dense"], r["neurons"]
        return {"dense_macs": total["dense"], "nonzero_macs": total["nonzero"] / n, "neurons": total["neurons"]}
    gen = torch.Generator().manual_seed(99)
    for b in torch.arange(n).split(200):
        model(d[0][b], record=rec, gen=gen)
    return {"sops": rec["sops"] / n, "updates": rec["updates"] / n, "analog_macs": rec["analog_macs"] / n,
            "spikes": rec["spikes"] / n, "rate": rec["spikes"] / rec["neuron_slots"]}


# ----- conversion of a trained ANN into an integrate-and-fire network -----
@torch.no_grad()
def normalise(ann, tr):
    """Data-based weight scaling: each layer is divided by the 99.9th percentile of its activations."""
    x = tr[0][:1000]
    if ann.kind == "cnn":
        x = x.view(-1, 1, 28, 28)
    prev, Ws = 1.0, []
    for i, l in enumerate(ann.L):
        z = apply(l, x)
        x = z if i == len(ann.L) - 1 else F.relu(z)
        lam = 1.0 if i == len(ann.L) - 1 else float(np.quantile(x.numpy(), 0.999))
        Ws.append(l.weight.clone() * prev / lam)
        prev = lam
    return Ws


@torch.no_grad()
def run_converted(kind, Ws, d, Ts):
    """Clock-driven integrate-and-fire simulation. A spike reaches the next layer one step later,
    which matches the order of operations in Brian 2 (thresholds, then synapses, then resets)."""
    L = layers(kind)
    for l, w in zip(L, Ws):
        l.weight.copy_(w)
    n = len(L)
    z, neurons = torch.zeros(1, 784), 0
    if kind == "cnn":
        z = z.view(-1, 1, 28, 28)
    for i, l in enumerate(L):
        z = apply(l, z)
        neurons += z.numel()
    acc_n = {T: 0 for T in Ts}
    cnt = {T: dict(sops=0.0, updates=0.0, analog_macs=0.0, spikes=0.0) for T in Ts}
    for b in torch.arange(len(d[0])).split(250):
        x = d[0][b]
        if kind == "cnn":
            x = x.view(-1, 1, 28, 28)
        cur = apply(L[0], x)
        analog = fanout_ops(L[0], x)
        v = [torch.zeros_like(cur)] + [None] * (n - 1)
        s_prev = [None] * n
        c = dict(sops=0.0, updates=0.0, analog_macs=analog, spikes=0.0)
        for t in range(1, max(Ts) + 1):
            v[0] = v[0] + cur
            s_now = [None] * n
            for i in range(n - 1):
                if v[i] is not None:
                    s_now[i] = (v[i] >= 1.0).float()
            for i in range(1, n):                       # deliver this step's spikes
                if s_now[i - 1] is None:
                    continue
                z = apply(L[i], s_now[i - 1])
                c["sops"] += fanout_ops(L[i], s_now[i - 1].flatten(1) if isinstance(L[i], nn.Linear) else s_now[i - 1])
                v[i] = z if v[i] is None else v[i] + z
            for i in range(n - 1):
                if s_now[i] is not None:
                    v[i] = v[i] - s_now[i]
                    c["spikes"] += s_now[i].sum().item()
            c["updates"] += neurons * len(b)           # every neuron is updated at every step
            if t in Ts:
                out = v[n - 1] if v[n - 1] is not None else torch.zeros(len(b), 10)
                acc_n[t] += (out.argmax(1) == d[1][b]).sum().item()
                for k in c:
                    cnt[t][k] += c[k]
    N = len(d[0])
    return [{"T": T, "acc": acc_n[T] / N, **{k: cnt[T][k] / N for k in cnt[T]}} for T in Ts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    tr, va, te = load()
    res = {"seed": a.seed, "runs": []}
    for kind in ("mlp", "cnn"):
        torch.manual_seed(a.seed)
        ann = ANN(kind)
        t0 = time.time()
        vacc = train(ann, tr, va, a.epochs, a.seed, 1e-3)
        r = {"arch": kind, "model": "ann", "val": vacc, "acc": accuracy(ann, te), **count(ann, te)}
        res["runs"].append(r); print(r, f"{time.time() - t0:.0f}s", flush=True)
        for rr in run_converted(kind, normalise(ann, tr), te, [4, 8, 16, 32, 64, 128]):
            r = {"arch": kind, "model": "converted", **rr}
            res["runs"].append(r); print(r, flush=True)
        if a.seed == 0:
            torch.save({"state": ann.state_dict(), "W": normalise(ann, tr)}, f"ann_{kind}_seed0.pt")
        for coding in ("rate", "direct"):
            for T in (1, 2, 4, 8, 16):
                torch.manual_seed(a.seed)
                m = SNN(kind, T, coding)
                t0 = time.time()
                vacc = train(m, tr, va, a.epochs, a.seed, 1e-3)
                r = {"arch": kind, "model": "trained", "coding": coding, "T": T, "val": vacc,
                     "acc": accuracy(m, te), **count(m, te)}
                res["runs"].append(r); print(r, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
