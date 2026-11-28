"""The conventional row-by-row network of rowrnn.py at a second learning rate, so that the
learning-rate choice offered to the spiking units is offered to it too.
Usage: python conv_row_lr.py --lr 0.01 --seed 0 --out runs/x.json"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "cpu"))
import torch, vision, rowrnn
torch.set_num_threads(1)
torch.set_flush_denormal(True)
ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--H", type=int, default=256)
ap.add_argument("--save")
a = ap.parse_args()
tr, va, te = vision.load()
torch.manual_seed(a.seed)
m = rowrnn.RowNet("rnn", False)
if a.H != 256:                      # same layers and initialisation with another width
    import torch.nn as nn
    torch.manual_seed(a.seed)
    m.H = a.H
    m.inp, m.rec = nn.Linear(28, a.H, bias=False), nn.Linear(a.H, a.H, bias=False)
    with torch.no_grad():
        nn.init.orthogonal_(m.rec.weight, gain=0.9)
    m.out = nn.Linear(a.H, 10, bias=False)
val = rowrnn.train(m, tr, va, a.seed, lr=a.lr)
r = {"task": "row", "unit": "conventional", "H": a.H, "lr": a.lr, "seed": a.seed, "val": val, "acc": rowrnn.acc(m, te)}
json.dump(r, open(a.out, "w"), indent=1)
if a.save:
    torch.save(m.state_dict(), a.save)
print(json.dumps(r), flush=True)
