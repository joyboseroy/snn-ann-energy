"""Table of measured time per operation.  Usage: python perop.py --results results --out tab_perop.tex"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = {}
for lib in ("vec", "sc"):
    runs = [json.load(open(os.path.join(a.results, f"res_cpu_{lib}_{i}.json"))) for i in range(3)]
    for arch in ("mlp", "cnn", "rnn", "lstm"):
        fits = [r["fit"][arch] for r in runs]
        out[(lib, arch)] = (1000 * np.median([f["ann_ns"] / f["M"] for f in fits]),
                            1000 * np.median([f["b"] for f in fits]))
t = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
     r" & \multicolumn{4}{c}{Vector instructions} & \multicolumn{4}{c}{Scalar} \\",
     r" & MLP & CNN & RNN & LSTM & MLP & CNN & RNN & LSTM \\", r"\midrule"]
for i, label in ((0, "Multiply-accumulate, conventional"), (1, "Spike-triggered addition")):
    cells = [out[(l, x)][i] for l in ("vec", "sc") for x in ("mlp", "cnn", "rnn", "lstm")]
    t.append(label + " (ps) & " + " & ".join(f"{c:.1f}" if c < 100 else f"{c:.0f}" for c in cells) + r" \\")
t += [r"\bottomrule", r"\end{tabular}"]
open(a.out, "w").write("\n".join(t) + "\n")
