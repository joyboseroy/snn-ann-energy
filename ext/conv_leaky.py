"""The conventional counterpart of the learned-decay spiking unit: a leaky tanh network,
v_t = beta v_{t-1} + g (input + recurrent),  h_t = tanh(v_t),  one learned beta per unit.
form "sum": g = 1;  form "mix": g = 1 - beta.   Training exactly as in rowrnn.py.

Usage: python conv_leaky.py --H 96 --form mix --lr 0.01 --seed 0 --out runs/x.json --save runs/x.pt"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "cpu"))
import torch
import torch.nn as nn
import vision, rowrnn

torch.set_num_threads(1)
torch.set_flush_denormal(True)


class Leaky(nn.Module):
    def __init__(self, H, form, beta0=0.5):
        super().__init__()
        self.H, self.form = H, form
        self.inp = nn.Linear(28, H, bias=False)
        self.rec = nn.Linear(H, H, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.rec.weight, gain=0.9)
        self.out = nn.Linear(H, 10, bias=False)
        self.beta = nn.Parameter(torch.full((H,), math.log(beta0 / (1 - beta0))))

    def forward(self, x):
        x = x.view(-1, 28, 28)
        a = self.inp(x)
        h = v = a.new_zeros(len(x), self.H)
        beta = torch.sigmoid(self.beta)
        g = 1.0 if self.form == "sum" else 1.0 - beta
        out = 0
        for t in range(28):
            v = beta * v + g * (a[:, t] + self.rec(h))
            h = torch.tanh(v)
            out = out + self.out(h)
        return out / 28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--form", choices=["sum", "mix"], required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save")
    a = ap.parse_args()
    tr, va, te = vision.load()
    torch.manual_seed(a.seed)
    m = Leaky(a.H, a.form)
    val = rowrnn.train(m, tr, va, a.seed, lr=a.lr)
    r = {"task": "row", "unit": "leaky", "H": a.H, "form": a.form, "lr": a.lr, "seed": a.seed, "val": val,
         "acc": rowrnn.acc(m, te), "params": sum(p.numel() for p in m.parameters())}
    json.dump(r, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(m.state_dict(), a.save)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
