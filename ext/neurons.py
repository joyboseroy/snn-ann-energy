"""Other spiking neurons and learning rules on the same tasks as the main study.

Images (MLP and CNN, direct coding): Izhikevich neurons.
Digits read row by row (256 recurrent units): leaky integrate-and-fire with learned decay and
threshold, adaptive-threshold (ALIF) and Izhikevich neurons, and a local learning rule (e-prop,
here: no gradient through the recurrent spikes).

Training budget, data, optimiser and checkpoint choice are those of vision.py and rowrnn.py.

Usage: python neurons.py image --arch mlp --T 8 --gain 30 --seed 0 --out runs/x.json
       python neurons.py row --unit alif [--eprop] --seed 0 --out runs/y.json
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "cpu"))
import torch
import torch.nn as nn
import torch.nn.functional as F
import vision, rowrnn

torch.set_num_threads(1)
torch.set_flush_denormal(True)

# Izhikevich's regular-spiking cell; one network timestep is 1 ms (explicit Euler)
A, B, C, D, VPEAK = 0.02, 0.2, -65.0, 8.0, 30.0


class Spike(torch.autograd.Function):
    """Step forward; 1 / (1 + k|x|)^2 backward."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = k
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g / (1 + ctx.k * x.abs()) ** 2, None


def izh_step(v, u, I, slope, bw=None, centre=None):
    vn = v + (0.04 * v * v + 5 * v + 140 - u + I)
    if bw is not None:
        # same forward value; the backward pass sees d vn / d v = bw instead of 1 + 0.08 v + 5,
        # which is larger than 1 near threshold and makes gradients grow through time
        lin = bw * v - u + I
        vn = lin + (vn - lin).detach()
    un = u + A * (B * v - u)
    if centre is None:
        s = Spike.apply((vn - VPEAK) / slope, 1.0)
    else:
        # spikes are still emitted at VPEAK; the surrogate gradient is centred lower, at `centre`
        soft = Spike.apply((vn - centre) / slope, 1.0)
        s = (vn >= VPEAK).to(vn.dtype) + soft - soft.detach()
    fired = s.detach()
    v = torch.where(fired > 0, torch.full_like(vn, C), vn.clamp(-100.0, VPEAK))
    u = un + D * s
    return v, u, s


class IzhSNN(nn.Module):
    def __init__(self, kind, T, gain, slope=30.0, bw=None, centre=None):
        super().__init__()
        self.kind, self.L, self.T, self.slope, self.bw = kind, vision.layers(kind), T, slope, bw
        self.gain = nn.Parameter(torch.full((len(self.L) - 1,), float(gain)))
        self.centre = centre

    def forward(self, x, record=None, gen=None):
        if self.kind == "cnn":
            x = x.view(-1, 1, 28, 28)
        n = len(self.L)
        v, u = [None] * n, [None] * n
        out, first = 0, None
        for t in range(self.T):
            s = x
            for i, l in enumerate(self.L):
                if i == 0:
                    if first is None:
                        first = vision.apply(l, s)
                        if record is not None:
                            record["analog_macs"] += vision.fanout_ops(l, s)
                    z = first
                else:
                    z = vision.apply(l, s)
                    if record is not None:
                        record["sops"] += vision.fanout_ops(l, s.flatten(1) if isinstance(l, nn.Linear) else s)
                if i == n - 1:
                    out = out + z
                    if record is not None:
                        record["readout"] += z.numel()
                    break
                if v[i] is None:
                    v[i] = torch.full_like(z, C)
                    u[i] = torch.full_like(z, B * C)
                v[i], u[i], s = izh_step(v[i], u[i], self.gain[i] * z, self.slope, self.bw, self.centre)
                if record is not None:
                    record["updates"] += z.numel()
                    record["spikes"] += s.sum().item()
                    record["neuron_slots"] += s.numel()
        return out / self.T


def train(model, tr, va, epochs, seed, lr, batch=64, clip=1.0):
    """As vision.train, with gradient-norm clipping (as in rowrnn.train)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state = -1, None
    for ep in range(epochs):
        for b in torch.randperm(len(tr[0]), generator=g).split(batch):
            opt.zero_grad()
            loss = F.cross_entropy(model(tr[0][b]), tr[1][b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        sch.step()
        with torch.no_grad():
            a = (model(va[0]).argmax(1) == va[1]).float().mean().item()
        if a >= best:
            best, state = a, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


@torch.no_grad()
def accuracy(model, d):
    return (model(d[0]).argmax(1) == d[1]).float().mean().item()


class RowNet(nn.Module):
    """The 256-unit row-by-row recurrent network of rowrnn.py with other spiking units."""

    def __init__(self, unit, eprop=False, gain=30.0, per_row=1, b0=0.5, rho0=0.9, beta0=0.5,
                 slope=30.0, bw=None, bias=None, rec_gain=0.5, centre=None):
        super().__init__()
        self.centre = centre
        self.unit, self.eprop, self.H, self.per_row, self.slope, self.bw = unit, eprop, 256, per_row, slope, bw
        H = self.H
        self.inp = nn.Linear(28, H, bias=False)
        self.rec = nn.Linear(H, H, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.rec.weight, gain=rec_gain)
            self.inp.weight *= 2.0
        self.out = nn.Linear(H, 10, bias=False)
        logit = lambda p: math.log(p / (1 - p))
        if unit in ("lif_learn", "alif"):
            self.beta = nn.Parameter(torch.full((H,), logit(beta0)))
        if unit == "lif_learn":
            self.th = nn.Parameter(torch.ones(H))
        if unit == "alif":
            self.rho = nn.Parameter(torch.full((H,), logit(rho0)))
            self.bump = nn.Parameter(torch.full((H,), float(b0)))
        if unit == "izh":
            self.gain = nn.Parameter(torch.tensor(float(gain)))
            self.bias = None
            if bias is not None:                      # learned constant (tonic) current, one per neuron
                self.bias = nn.Parameter(torch.full((H,), float(bias)))

    def forward(self, x, record=None, gen=None):
        x = x.view(-1, 28, 28)
        a = self.inp(x)
        H, N = self.H, len(x)
        h = a.new_zeros(N, H)
        v = a.new_full((N, H), C if self.unit == "izh" else 0.0)
        w = a.new_full((N, H), B * C) if self.unit == "izh" else a.new_zeros(N, H)   # second state
        out = 0
        T = 28 * self.per_row
        for t in range(T):
            cur = a[:, t // self.per_row] + self.rec(h.detach() if self.eprop else h)
            if self.unit == "izh":
                I = self.gain * cur
                if self.bias is not None:
                    I = I + self.bias
                v, w, h = izh_step(v, w, I, self.slope, self.bw, self.centre)
            elif self.unit == "alif":
                beta, rho = torch.sigmoid(self.beta), torch.sigmoid(self.rho)
                th = 1.0 + self.bump * w
                v = beta * v + cur
                h = Spike.apply(v - th, 2.0)
                v = v - h.detach()
                w = rho * w + h
            else:
                beta = torch.sigmoid(self.beta) if self.unit == "lif_learn" else 0.5
                th = self.th if self.unit == "lif_learn" else 1.0
                v = beta * v + cur
                h = Spike.apply(v - th, 2.0)
                v = v - (th * h).detach()
            if record is not None:
                n = h.sum().item()
                if t < T - 1:
                    record["sops"] += n * H
                record["sops"] += n * 10
                if t % self.per_row == 0:
                    record["analog"] += (x[:, t // self.per_row] != 0).sum().item() * H
                record["spikes"] += n
                record["slots"] += h.numel()
            out = out + self.out(h)
        return out / T


def run_image(a):
    tr, va, te = vision.load()
    torch.manual_seed(a.seed)
    m = IzhSNN(a.arch, a.T, a.gain, a.slope, a.bw, a.centre)
    t0 = time.time()
    val = train(m, tr, va, a.epochs, a.seed, a.lr)
    r = {"task": "image", "arch": a.arch, "unit": "izh", "T": a.T, "gain": a.gain, "slope": a.slope, "bw": a.bw, "bias": a.bias, "rec_gain": a.rec_gain, "centre": a.centre, "lr": a.lr,
         "seed": a.seed, "epochs": a.epochs, "val": val, "acc": accuracy(m, te),
         "params": sum(p.numel() for p in m.parameters())}
    rec = {k: 0.0 for k in ("sops", "updates", "analog_macs", "spikes", "neuron_slots", "readout")}
    with torch.no_grad():
        for b in torch.arange(len(te[0])).split(200):
            m(te[0][b], record=rec)
    n = len(te[0])
    r.update({k: rec[k] / n for k in ("sops", "updates", "analog_macs", "spikes")},
             rate=rec["spikes"] / rec["neuron_slots"], readout=rec["readout"] / n, seconds=time.time() - t0)
    return m, r


def run_row(a):
    tr, va, te = vision.load()
    torch.manual_seed(a.seed)
    m = RowNet(a.unit, a.eprop, a.gain, a.per_row, a.b0, a.rho0, a.beta0, a.slope, a.bw, a.bias, a.rec_gain, a.centre)
    t0 = time.time()
    val = train(m, tr, va, a.epochs, a.seed, a.lr)
    r = {"task": "row", "unit": a.unit, "eprop": a.eprop, "gain": a.gain, "per_row": a.per_row, "b0": a.b0,
         "rho0": a.rho0, "beta0": a.beta0, "slope": a.slope, "bw": a.bw, "bias": a.bias, "rec_gain": a.rec_gain, "centre": a.centre, "lr": a.lr, "seed": a.seed, "epochs": a.epochs, "val": val,
         "acc": accuracy(m, te), "params": sum(p.numel() for p in m.parameters())}
    rec = dict(sops=0.0, analog=0.0, spikes=0.0, slots=0.0)
    with torch.no_grad():
        m(te[0], record=rec)
    n = len(te[0])
    r.update(sops=rec["sops"] / n, analog_macs=rec["analog"] / n, spikes=rec["spikes"] / n,
             rate=rec["spikes"] / rec["slots"], updates=256 * 28 * a.per_row, seconds=time.time() - t0)
    return m, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["image", "row"])
    ap.add_argument("--arch", default="mlp")
    ap.add_argument("--unit", default="lif", choices=["lif", "lif_learn", "alif", "izh"])
    ap.add_argument("--eprop", action="store_true")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--gain", type=float, default=30.0)
    ap.add_argument("--slope", type=float, default=30.0)
    ap.add_argument("--bw", type=float)
    ap.add_argument("--bias", type=float)
    ap.add_argument("--centre", type=float)
    ap.add_argument("--rec-gain", type=float, default=0.5)
    ap.add_argument("--per-row", type=int, default=1)
    ap.add_argument("--b0", type=float, default=0.5)
    ap.add_argument("--rho0", type=float, default=0.9)
    ap.add_argument("--beta0", type=float, default=0.5)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save")
    a = ap.parse_args()
    a.epochs = a.epochs or (20 if a.task == "image" else 40)
    a.lr = a.lr or (1e-3 if a.task == "image" else 3e-3)
    m, r = (run_image if a.task == "image" else run_row)(a)
    json.dump(r, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(m.state_dict(), a.save)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
