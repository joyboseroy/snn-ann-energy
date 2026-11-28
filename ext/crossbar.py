"""A counting model of analog in-memory computing applied to the networks of lowbit.py.

A weight array is read one input bit (or one spike) at a time. Two counts per image:
  A  cell reads: active input bits (or spikes) times the connections they drive;
  C  column read-outs: output columns times read cycles.
Conventional, b-bit activations: 8 cycles for the 8-bit pixels, b cycles for every hidden layer.
Spiking, direct coding, T steps: 8 cycles for the pixels (computed once), T for every later layer.
Energy is e_cell A + e_col C, so for any positive e_cell and e_col the ratio spiking/conventional lies
between A_s/A_c and C_s/C_c. Peripheral circuits, writes and device errors are not counted.
Writes res_crossbar.json.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import torch
import vision


def columns(kind):
    x = torch.zeros(1, 1, 28, 28) if kind == "cnn" else torch.zeros(1, 784)
    out = []
    for l in vision.layers(kind):
        if isinstance(l, torch.nn.Linear):
            x = x.flatten(1)
        x = vision.apply(l, x)
        out.append(x.numel())
    return out


res = {}
for arch, T, low in (("mlp", 2, 1), ("cnn", 2, 2)):
    n = columns(arch)
    load = lambda side, k, s: json.load(open(os.path.join(HERE, "runs", f"low_{arch}_{side}_{'b' if side == 'ann' else 'T'}{k}_l0_s{s}.json")))
    o = {"columns": n, "T": T, "low_bits": low, "rows": {}}
    for name, side, k in (("conv8", "ann", 8), ("convlow", "ann", low), ("spiking", "snn", T)):
        R = [load(side, k, s) for s in (0, 1, 2)]
        if side == "ann":
            A = np.mean([r["count"]["bitops"] for r in R])
            C = np.mean([r["count"]["conversions"] for r in R])
            assert abs(C - (8 * n[0] + k * sum(n[1:]))) < 1e-6
        else:
            A = np.mean([r["count"]["first_bitops"] + r["count"]["sops"] for r in R])
            C = 8 * n[0] + k * sum(n[1:])
        o["rows"][name] = {"k": k, "A": float(A), "C": float(C), "acc": float(np.mean([r["acc"] for r in R])),
                           "first_A_share": float(np.mean([(r["count"].get("first_bitops") or 0) for r in R]) / A)}
    s = o["rows"]["spiking"]
    for ref in ("conv8", "convlow"):
        c = o["rows"][ref]
        o[f"vs_{ref}"] = {"A": s["A"] / c["A"], "C": s["C"] / c["C"]}
    res[arch] = o
json.dump(res, open(os.path.join(HERE, "res_crossbar.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
