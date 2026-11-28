"""Train image networks at further learning rates, the same choices for both sides.

  python retune_img.py KIND SIDE LR SEED --out runs/rt_....json
    KIND mlp|cnn ; SIDE w0..wN (conventional width index), full, rate1, rate2, direct1, direct2
Weights are saved beside the result file (.pt).
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "cpu"))
import torch
import torch.nn as nn
import vision

WIDTHS = {"mlp": (32, 64, 128, 160, 192),
          "cnn": ((4, 8, 32), (8, 16, 64), (12, 24, 96), (14, 28, 112))}


def conventional(kind, side):
    net = vision.ANN(kind)
    if side != "full":
        wd = WIDTHS[kind][int(side[1:])]
        if kind == "mlp":
            net.L = nn.ModuleList([nn.Linear(784, wd, bias=False), nn.Linear(wd, wd, bias=False),
                                   nn.Linear(wd, 10, bias=False)])
        else:
            a, c, h = wd
            net.L = nn.ModuleList([nn.Conv2d(1, a, 5, 2, 2, bias=False), nn.Conv2d(a, c, 3, 2, 1, bias=False),
                                   nn.Linear(c * 49, h, bias=False), nn.Linear(h, 10, bias=False)])
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind"); ap.add_argument("side"); ap.add_argument("lr", type=float)
    ap.add_argument("seed", type=int); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    tr, va, te = vision.load()
    torch.manual_seed(a.seed)
    if a.side == "full" or a.side.startswith("w"):
        m = conventional(a.kind, a.side)
    else:
        coding = a.side.rstrip("0123456789")
        m = vision.SNN(a.kind, int(a.side[len(coding):]), coding)
    t0 = time.time()
    v = vision.train(m, tr, va, 20, a.seed, a.lr)
    r = dict(kind=a.kind, side=a.side, lr=a.lr, seed=a.seed, val=v, acc=vision.accuracy(m, te), secs=time.time() - t0)
    torch.save(m.state_dict(), a.out.replace(".json", ".pt"))
    json.dump(r, open(a.out, "w"))
    print(r)
