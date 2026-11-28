"""Further validation-only tries for the spiking simple recurrent net (seed 0, lr 3e-3)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, torch.nn as nn
import vision, rowrnn
tr, va, te = vision.load()
for name, gain_in, gain_rec, beta in (("small_rec", 1.0, 0.2, 0.9), ("slow_leak", 1.0, 0.5, 0.97), ("fast_leak", 1.0, 0.5, 0.5)):
    torch.manual_seed(0)
    m = rowrnn.RowNet("rnn", True)
    with torch.no_grad():
        nn.init.orthogonal_(m.rec.weight, gain=gain_rec)
        m.inp.weight *= gain_in
    src = open(rowrnn.__file__).read()
    ns = {"__name__": "x", "__file__": rowrnn.__file__}
    exec(compile(src.replace("v = 0.9 * v + cur", f"v = {beta} * v + cur"), "rowrnn", "exec"), ns)
    m.__class__ = ns["RowNet"]
    print(name, "val", round(rowrnn.train(m, tr, va, 0, 3e-3), 4), flush=True)
