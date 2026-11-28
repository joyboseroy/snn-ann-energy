"""Summarise the low-bit and activity-penalty grid (lowbit.py). Writes res_lowbit_summary.json.

For each side (conventional with b-bit activations, spiking with T steps) and seed, the network with
the fewest operations among all settings whose VALIDATION accuracy is within one point of the
floating-point conventional network of that seed is chosen; its test accuracy and test operation
count are reported. Conventional operations: multiply-accumulates with zero skipping. Spiking
operations: spike-caused operations plus the analog first-layer ones, counted with zero skipping."""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "runs", "low_*.json"))]
S = {}


def ops(r, key):
    c = r[key]
    return c["nonzero"] if r["side"] == "ann" else c["sops"] + c["analog_macs"]


for arch in ("mlp", "cnn"):
    base = {r["seed"]: r for r in R if r["arch"] == arch and r["side"] == "float"}
    out = {"float_acc": np.mean([base[s]["acc"] for s in base]), "M": base[0]["dense"], "pick": {}, "grid": []}
    for side in ("ann", "snn"):
        for penal in (False, True):
            per = []
            for s in (0, 1, 2):
                c = [r for r in R if r["arch"] == arch and r["side"] == side and r["seed"] == s
                     and (penal or r["lam"] == 0) and r["val"] >= base[s]["val"] - 0.01 - 1e-9]
                if not c:
                    per.append(None)
                    continue
                best = min(c, key=lambda r: ops(r, "val_count"))
                per.append({"seed": s, "lam": best["lam"], "bits": best.get("bits"), "T": best.get("T"),
                            "val": best["val"], "acc": best["acc"], "ops": ops(best, "count"),
                            "spike_ops": best["count"].get("sops"),
                            "bitops": best["count"].get("bitops"),
                            "first_bitops": best["count"].get("first_bitops")})
            out["pick"][f"{side}_{'pen' if penal else 'nopen'}"] = per
    for side in ("ann", "snn"):
        for k in sorted({r.get("bits") or r.get("T") for r in R if r["side"] == side and r["arch"] == arch}):
            for lam in sorted({r["lam"] for r in R if r["side"] == side}):
                c = [r for r in R if r["arch"] == arch and r["side"] == side and (r.get("bits") or r.get("T")) == k
                     and r["lam"] == lam]
                out["grid"].append({"side": side, "k": k, "lam": lam, "val": np.mean([r["val"] for r in c]),
                                    "acc": np.mean([r["acc"] for r in c]), "ops": np.mean([ops(r, "count") for r in c]),
                                    "sops": np.mean([r["count"].get("sops", 0) for r in c]),
                                    "bitops": np.mean([r["count"].get("bitops", 0) for r in c]),
                                    "first_bitops": np.mean([r["count"].get("first_bitops", 0) for r in c]),
                                    "margin_met": sum(r["val"] >= base[r["seed"]]["val"] - 0.01 - 1e-9 for r in c),
                                    "n": len(c)})
    S[arch] = out
json.dump(S, open(os.path.join(HERE, "res_lowbit_summary.json"), "w"), indent=1)
if __name__ == "__main__":
    for arch, o in S.items():
        print(arch, o["float_acc"], o["M"])
        for g in o["grid"]:
            print("  %s k=%d lam=%-5g val %.3f acc %.3f ops %8.0f sops %8.0f bitops %8.0f first %8.0f met %d/%d" % (
                g["side"], g["k"], g["lam"], g["val"], g["acc"], g["ops"], g["sops"], g["bitops"], g["first_bitops"], g["margin_met"], g["n"]))
        for k, v in o["pick"].items():
            print(" ", k, [None if p is None else (p["bits"] or p["T"], p["lam"], round(p["acc"], 3), round(p["ops"])) for p in v],
                  "mean ops", np.mean([p["ops"] for p in v if p]), "acc", np.mean([p["acc"] for p in v if p]))
