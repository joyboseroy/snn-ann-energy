"""Validation only: decay and surrogate slope of the spiking simple recurrent net (seed 0, lr 3e-3)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import vision, rowrnn
beta, slope = float(sys.argv[1]), float(sys.argv[2])
def back(ctx, g):
    v, = ctx.saved_tensors
    return g / (1 + slope * v.abs()) ** 2
vision.Spike.backward = staticmethod(back)
src = open(rowrnn.__file__).read()
ns = {"__name__": "x", "__file__": rowrnn.__file__}
exec(compile(src.replace("v = 0.9 * v + cur", f"v = {beta} * v + cur"), "rowrnn", "exec"), ns)
tr, va, te = vision.load()
torch.manual_seed(0)
m = ns["RowNet"]("rnn", True)
print("beta", beta, "slope", slope, "val", round(ns["train"](m, tr, va, 0, 3e-3), 4), flush=True)
