"""Fewer events on both sides of the image pairs, and noisy weights.

conventional : hidden activations rounded to b bits (b = 1, 2, 4, 8) with a learned clipping level
spiking      : leaky integrate-and-fire networks of vision.py, direct coding, T timesteps
Both may be trained with the same penalty on activity: lam times the (differentiable) number of
operations caused by hidden activity, divided by the dense operation count.

For each network we record accuracy, operations if zeros are skipped (conventional), operations
caused by spikes (spiking), and the number of active bits times fan-out when inputs are fed one bit at
a time (used for the crossbar estimate). With lam = 0 the test accuracy is also measured with the
weights disturbed: each weight multiplied by 1 + sigma * N(0,1), ten draws.

Usage: python lowbit.py ann --arch mlp --bits 2 --lam 0.1 --seed 0 --out runs/x.json
       python lowbit.py snn --arch mlp --T 1 --lam 0.1 --seed 0 --out runs/y.json
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import torch.nn as nn
import torch.nn.functional as F
import vision

torch.set_num_threads(1)
torch.set_flush_denormal(True)
SIGMAS = (0.05, 0.1, 0.2, 0.4)
DRAWS = 10


def fan(layer):
    """Connections made by one input value (average over input positions for convolutions)."""
    if isinstance(layer, nn.Linear):
        return layer.out_features
    return None


def ops_per_input(layer, x):
    """Differentiable: sum of x * (connections of that input position), x >= 0."""
    if isinstance(layer, nn.Linear):
        return x.sum() * layer.out_features
    return F.conv2d(x, torch.ones_like(layer.weight), stride=layer.stride, padding=layer.padding).sum()


class QANN(nn.Module):
    def __init__(self, kind, bits):
        super().__init__()
        self.kind, self.L, self.bits = kind, vision.layers(kind), bits
        self.alpha = nn.Parameter(torch.ones(len(self.L) - 1))

    def forward(self, x, record=None, penalty=None):
        if self.kind == "cnn":
            x = x.view(-1, 1, 28, 28)
        levels = 2 ** self.bits - 1
        for i, l in enumerate(self.L):
            if isinstance(l, nn.Linear):
                x = x.flatten(1)
            if record is not None:
                record["dense"] += vision.dense_ops(l, x) * len(x)
                record["nonzero"] += vision.fanout_ops(l, x)
                # inputs are non-negative integers on a grid: pixels on 8 bits, hidden values on b bits
                n_bits = 8 if i == 0 else self.bits
                top = 255 if i == 0 else levels
                code = torch.round(x / (1.0 if i == 0 else self.alpha[i - 1]) * top).long()
                for k in range(n_bits):
                    record["bitops"] += vision.fanout_ops(l, ((code >> k) & 1).float())
                record["conversions"] += n_bits * vision.apply(l, x).numel()
            z = vision.apply(l, x)
            if i == len(self.L) - 1:
                return z
            a = self.alpha[i]
            y = torch.clamp(z / a, 0.0, 1.0)
            q = y + (torch.round(y * levels) / levels - y).detach()
            if penalty is not None:
                penalty.append(ops_per_input(self.L[i + 1], q.flatten(1) if isinstance(self.L[i + 1], nn.Linear) else q))
            x = a * q


class SNN(vision.SNN):
    """vision.SNN with direct coding, also returning the differentiable spike-caused operations."""

    def forward(self, x, record=None, gen=None, penalty=None):
        if penalty is None:
            return super().forward(x, record=record, gen=gen)
        if self.kind == "cnn":
            x = x.view(-1, 1, 28, 28)
        n = len(self.L)
        v, out = [None] * n, 0
        first = vision.apply(self.L[0], x)
        for t in range(self.T):
            s = x
            for i, l in enumerate(self.L):
                z = first if i == 0 else vision.apply(l, s)
                if i == n - 1:
                    out = out + z
                    break
                v[i] = z if v[i] is None else self.beta * v[i] + z
                s = vision.Spike.apply(v[i] - 1.0)
                v[i] = v[i] - s.detach()
                nxt = self.L[i + 1]
                penalty.append(ops_per_input(nxt, s.flatten(1) if isinstance(nxt, nn.Linear) else s))
        return out / self.T


def dense_total(kind):
    x = torch.zeros(1, 1, 28, 28) if kind == "cnn" else torch.zeros(1, 784)
    tot = 0.0
    for l in vision.layers(kind):
        x = x.flatten(1) if isinstance(l, nn.Linear) else x
        tot += vision.dense_ops(l, x)
        x = vision.apply(l, x)
    return tot


def train(model, tr, va, seed, lam, M, epochs=20, lr=1e-3):
    """vision.train with the activity penalty; the checkpoint with the best validation accuracy."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = -1, None
    for ep in range(epochs):
        for b in torch.randperm(len(tr[0]), generator=g).split(64):
            opt.zero_grad()
            pen = [] if lam else None
            kw = {"penalty": pen} if lam else {}
            if isinstance(model, SNN):
                kw["gen"] = g
            loss = F.cross_entropy(model(tr[0][b], **kw), tr[1][b])
            if lam:
                loss = loss + lam * sum(pen) / (len(b) * M)
            loss.backward()
            opt.step()
        sch.step()
        with torch.no_grad():
            a = (model(va[0]).argmax(1) == va[1]).float().mean().item()
        if a >= best:
            best, state = a, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


@torch.no_grad()
def count(model, d):
    n = len(d[0])
    if isinstance(model, QANN):
        rec = dict(dense=0.0, nonzero=0.0, bitops=0.0, conversions=0.0)
        for b in torch.arange(n).split(200):
            model(d[0][b], record=rec)
        return {k: v / n for k, v in rec.items()}
    r = vision.count(model, d)
    # first layer: pixels fed one bit at a time on a crossbar
    x = d[0].view(-1, 1, 28, 28) if model.kind == "cnn" else d[0]
    code = torch.round(x * 255).long()
    first = sum(vision.fanout_ops(model.L[0], ((code >> k) & 1).float()) for k in range(8)) / n
    return {"sops": r["sops"], "analog_macs": r["analog_macs"], "spikes": r["spikes"], "updates": r["updates"],
            "rate": r["rate"], "first_bitops": first}


@torch.no_grad()
def noisy(model_or_fn, weights, sigma, seed):
    """Mean test accuracy over DRAWS disturbed copies of the weights; restores them."""
    gen = torch.Generator().manual_seed(5000 + seed)
    clean = [w.clone() for w in weights]
    acc = []
    for _ in range(DRAWS):
        for w, c in zip(weights, clean):
            w.copy_(c * (1 + sigma * torch.randn(c.shape, generator=gen)))
        acc.append(model_or_fn())
    for w, c in zip(weights, clean):
        w.copy_(c)
    return sum(acc) / len(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["ann", "snn", "float"])
    ap.add_argument("--arch", required=True)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tr, va, te = vision.load()
    M = dense_total(a.arch)
    torch.manual_seed(a.seed)
    t0 = time.time()
    r = {"side": a.side, "arch": a.arch, "lam": a.lam, "seed": a.seed, "dense": M}
    if a.side == "float":
        # the conventional network of the main study (ReLU, floating point) and its converted form
        m = vision.ANN(a.arch)
        r["val"] = vision.train(m, tr, va, 20, a.seed, 1e-3)
        r["acc"] = vision.accuracy(m, te)
        weights = [l.weight for l in m.L]
        r["noise"] = {str(s): noisy(lambda: vision.accuracy(m, te), weights, s, a.seed) for s in SIGMAS}
        chosen = json.load(open(os.path.join(HERE, "../out/summary.json")))["vision"]
        T = [p for e in chosen if e["arch"] == a.arch and e["method"] == "converted" for p in e["per"]
             if p["seed"] == a.seed][0]["T"]
        W = vision.normalise(m, tr)
        run = lambda: vision.run_converted(a.arch, W, te, [T])[0]["acc"]
        r["converted"] = {"T": T, "acc": run(), "noise": {str(s): noisy(run, W, s, a.seed) for s in SIGMAS}}
    else:
        m = QANN(a.arch, a.bits) if a.side == "ann" else SNN(a.arch, a.T, "direct")
        r.update({"bits": a.bits} if a.side == "ann" else {"T": a.T})
        r["val"] = train(m, tr, va, a.seed, a.lam, M)
        acc = (lambda: (m(te[0]).argmax(1) == te[1]).float().mean().item())
        with torch.no_grad():
            r["acc"] = acc()
        r["val_count"] = count(m, va)
        r["count"] = count(m, te)
        if a.lam == 0:
            r["noise"] = {str(s): noisy(acc, [l.weight for l in m.L], s, a.seed) for s in SIGMAS}
    r["seconds"] = time.time() - t0
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
