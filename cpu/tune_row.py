"""Validation-only tuning of the spiking recurrent nets (seed 0). Test images are not touched."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import vision, rowrnn

kind, variant = sys.argv[1], sys.argv[2]
tr, va, te = vision.load()
lr = 1e-3
if variant in ("slope2", "slope2lr"):
    def back(ctx, g):
        v, = ctx.saved_tensors
        return g / (1 + 2 * v.abs()) ** 2
    vision.Spike.backward = staticmethod(back)
if variant in ("lr3", "slope2lr"):
    lr = 3e-3
if variant == "ep80":
    rowrnn.EPOCHS = 80
for spiking in ((True,) if variant.startswith("slope") else (False, True)):
    torch.manual_seed(0)
    m = rowrnn.RowNet(kind, spiking)
    v = rowrnn.train(m, tr, va, 0, lr)
    print(kind, variant, "spiking" if spiking else "ann", "val", round(v, 4), flush=True)
