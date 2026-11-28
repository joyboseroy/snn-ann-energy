"""Matched recurrent pairs on the same 5,000 digit images, read one 28-pixel row at a time.

rnn : 28 inputs -> 256 recurrent units -> 10 outputs. The unit is tanh, or a leaky
      integrate-and-fire neuron (decay 0.5, reset by subtraction).
lstm: 28 inputs -> 128 LSTM units -> 10 outputs. In the spiking one the unit output is a spike
      with a learned threshold; gates and cell state stay real.
No bias terms except in the LSTM gates (both versions). 28 steps, one per row; the output is
taken at every step and averaged. Pixel values enter both versions as ordinary numbers.

The spiking version can hold each row for several steps (--steps), as the image pairs use several
timesteps.

Usage: python rowrnn.py --kind rnn --seed 0 --out res_row_rnn_0.json
       python rowrnn.py --kind rnn --seed 0 --steps 2 --out res_row_rnn_k2_0.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import torch.nn as nn
import torch.nn.functional as F
import vision

EPOCHS = 40
LR = 3e-3                      # both versions of both pairs
RNN_BETA = 0.5                 # decay and gradient slope of the spiking simple recurrent net,
RNN_SLOPE = 2.0                # chosen on validation images with seed 0 (tune_*.py)


class Spike(vision.Spike):
    """Same threshold as the image networks, with a wider surrogate gradient."""

    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors
        return g / (1 + RNN_SLOPE * v.abs()) ** 2


class RowNet(nn.Module):
    def __init__(self, kind, spiking, steps=1):
        super().__init__()
        self.kind, self.spiking, self.steps = kind, spiking, steps
        if kind == "rnn":
            self.H = 256
            self.inp = nn.Linear(28, self.H, bias=False)
            self.rec = nn.Linear(self.H, self.H, bias=False)
            with torch.no_grad():
                nn.init.orthogonal_(self.rec.weight, gain=0.5 if spiking else 0.9)
                if spiking:
                    self.inp.weight *= 2.0
        else:
            self.H = 128
            self.inp = nn.Linear(28, 4 * self.H)                      # gate order: i, f, g, o
            self.rec = nn.Linear(self.H, 4 * self.H, bias=False)
            with torch.no_grad():
                self.inp.bias.zero_()
                self.inp.bias[self.H: 2 * self.H] = 1.0               # forget gate open at the start
            if spiking:
                self.th = nn.Parameter(torch.full((self.H,), 0.1))
        self.out = nn.Linear(self.H, 10, bias=False)

    def forward(self, x, record=None, gen=None):
        x = x.view(-1, 28, 28)
        a = self.inp(x)
        H = self.H
        h = a.new_zeros(len(x), H)
        v = a.new_zeros(len(x), H)                                    # membrane (rnn) or cell state (lstm)
        out = 0
        T = 28 * self.steps
        for t in range(T):
            cur = a[:, t // self.steps]                               # each row is held for `steps` steps
            if self.kind == "lstm":
                i, f, g, o = (cur + self.rec(h)).chunk(4, 1)
                v = torch.sigmoid(f) * v + torch.sigmoid(i) * torch.tanh(g)
                h = torch.sigmoid(o) * torch.tanh(v)
                if self.spiking:
                    h = vision.Spike.apply(h - self.th)
            elif self.spiking:
                v = RNN_BETA * v + cur + self.rec(h)
                h = Spike.apply(v - 1.0)
                v = v - h.detach()
            else:
                h = torch.tanh(cur + self.rec(h))
            if record is not None and self.spiking:
                n = h.sum().item()
                if t < T - 1:
                    record["sops"] += n * self.rec.out_features      # recurrent connections
                record["sops"] += n * 10
                if t % self.steps == 0:                       # input current computed once per row
                    record["analog"] += (x[:, t // self.steps] != 0).sum().item() * self.inp.out_features
                record["spikes"] += n
                record["slots"] += h.numel()
            out = out + self.out(h)
        return out / T


def train(model, tr, va, seed, lr=LR):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, state = -1, None
    for ep in range(EPOCHS):
        for b in torch.randperm(len(tr[0]), generator=g).split(64):
            opt.zero_grad()
            F.cross_entropy(model(tr[0][b]), tr[1][b]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        a = acc(model, va)
        if a >= best:
            best, state = a, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


@torch.no_grad()
def acc(model, d):
    return (model(d[0]).argmax(1) == d[1]).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["rnn", "lstm"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=0, help="train only the spiking net with this many steps per row")
    a = ap.parse_args()
    tr, va, te = vision.load()
    res = []
    for spiking in ((True,) if a.steps else (False, True)):
        torch.manual_seed(a.seed)
        k = a.steps or 1
        m = RowNet(a.kind, spiking, k)
        t0 = time.time()
        v = train(m, tr, va, a.seed)
        r = dict(steps=k if spiking else 1, kind=a.kind, seed=a.seed, spiking=spiking, params=sum(p.numel() for p in m.parameters()), val=v, acc=acc(m, te))
        if spiking:
            rec = dict(sops=0.0, analog=0.0, spikes=0.0, slots=0.0)
            with torch.no_grad():
                m(te[0], record=rec)
            n = len(te[0])
            r.update(sops=rec["sops"] / n, analog=rec["analog"] / n, rate=rec["spikes"] / rec["slots"])
        torch.save(m.state_dict(), f"row_{a.kind}_{'snn' + (str(k) if k > 1 else '') if spiking else 'ann'}_seed{a.seed}.pt")
        res.append(r)
        print(r, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
