"""Control: narrower conventional recurrent nets, trained like the full-width ones.

Usage: python small_ann.py KIND      (writes res_small_KIND.json and row_KIND_small{W}_seed{S}.pt)
"""
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import torch.nn as nn
import vision, rowrnn


class Small(rowrnn.RowNet):
    def __init__(self, kind, H):
        nn.Module.__init__(self)
        self.kind, self.spiking, self.steps, self.H = kind, False, 1, H
        g = 4 if kind == "lstm" else 1
        self.inp = nn.Linear(28, g * H, bias=kind == "lstm")
        self.rec = nn.Linear(H, g * H, bias=False)
        with torch.no_grad():
            if kind == "rnn":
                nn.init.orthogonal_(self.rec.weight, gain=0.9)
            else:
                self.inp.bias.zero_()
                self.inp.bias[H: 2 * H] = 1.0
        self.out = nn.Linear(H, 10, bias=False)


if __name__ == "__main__":
    kind = sys.argv[1]
    tr, va, te = vision.load()
    res = []
    for H in ((16, 32, 64, 96, 128, 192) if kind == "rnn" else (16, 32, 48, 64, 96)):
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            m = Small(kind, H)
            v = rowrnn.train(m, tr, va, seed)
            res.append(dict(kind=kind, H=H, seed=seed, val=v, acc=rowrnn.acc(m, te),
                            params=sum(p.numel() for p in m.parameters())))
            torch.save(m.state_dict(), f"row_{kind}_small{H}_seed{seed}.pt")
            print(res[-1], flush=True)
            json.dump(res, open(f"res_small_{kind}.json", "w"), indent=1)
