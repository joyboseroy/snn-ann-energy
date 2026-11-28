"""Summarise res_img_lr_{vec,sc}_{0,1,2}.json: medians over repeats, then means and ranges over seeds."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for lib in ("vec", "sc"):
    reps = [json.load(open(os.path.join(HERE, f"res_img_lr_{lib}_{r}.json")))["pairs"] for r in range(3)]
    for arch in ("mlp", "cnn"):
        for coding in ("rate", "direct"):
            rows = []
            for seed in (0, 1, 2):
                ps = [[p for p in r if (p["arch"], p["seed"], p["coding"]) == (arch, seed, coding)][0] for r in reps]
                q = ps[0]
                M = q["same"]["M"]
                rows.append(dict(seed=seed, met=q["met"], T=q["spk"]["T"], spk=q["spk"], same=q["same"],
                                 equal=q["equal"], r=q["spk"]["sops"] / M, d=q["spk"]["analog"] / M,
                                 ratio_same=float(np.median([p["ratio_same"] for p in ps])),
                                 ratio_equal=float(np.median([p["ratio_equal"] for p in ps]))))
            m = lambda f: float(np.mean([f(x) for x in rows]))
            rng = lambda k: [min(x[k] for x in rows), m(lambda x: x[k]), max(x[k] for x in rows)]
            out[f"{lib} {arch} {coding}"] = dict(
                T=sorted({x["T"] for x in rows}), met=all(x["met"] for x in rows),
                acc_same=m(lambda x: x["same"]["acc"]), acc_spk=m(lambda x: x["spk"]["acc"]),
                acc_equal=m(lambda x: x["equal"]["acc"]), r=m(lambda x: x["r"]),
                ratio_same=rng("ratio_same"), ratio_equal=rng("ratio_equal"),
                widths=[x["equal"]["side"] for x in rows], lrs=[(x["spk"]["lr"], x["same"]["lr"], x["equal"]["lr"]) for x in rows],
                per_seed=rows)
json.dump(out, open(os.path.join(HERE, "res_img_lr_summary.json"), "w"), indent=1)
for k, v in out.items():
    print(k, "T", v["T"], v["met"], "acc %.1f/%.1f/%.1f" % (100*v["acc_same"], 100*v["acc_spk"], 100*v["acc_equal"]),
          "r %.2f" % v["r"], "same %.2f(%.2f-%.2f)" % (v["ratio_same"][1], v["ratio_same"][0], v["ratio_same"][2]),
          "equal %.2f(%.2f-%.2f)" % (v["ratio_equal"][1], v["ratio_equal"][0], v["ratio_equal"][2]), v["widths"])
