"""Summarise res_row_learn_{vec,sc}_{0,1,2}.json: time and operation ratios of the learned-decay
spiking network against (a) the 256-unit tanh network, (b) the smallest conventional network of any
trained configuration whose validation accuracy (mean over seeds) is at least the spiking one's, and
(c) the smallest within one point of it. Writes res_row_summary.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
S = {}
for lib in ("vec", "sc"):
    R = [json.load(open(os.path.join(HERE, f"res_row_learn_{lib}_{r}.json"))) for r in (0, 1, 2)]
    conf = R[0]["configs"]

    def ns(seed, pred):                       # median over repeats
        return float(np.median([[n for n in r["seeds"][seed]["nets"] if pred(n)][0]["ns"] for r in R]))

    def net(seed, pred):
        return [n for n in R[0]["seeds"][seed]["nets"] if pred(n)][0]

    out = {}
    for name, meth in (("learned", "learned"), ("fixed", "direct")):
        spk = [net(s, lambda n: n["method"] == meth) for s in range(3)]
        val, acc = np.mean([n["val"] for n in spk]), np.mean([n["acc"] for n in spk])
        sops, analog = np.mean([n["sops"] for n in spk]), np.mean([n["analog"] for n in spk])
        o = {"val": val, "acc": acc, "sops": sops, "analog": analog, "rows": {}}
        ladder = sorted(conf, key=lambda c: (c["M"], -c["val"]))
        picks = {"same": [c for c in conf if c["kind"] == "plain" and c["width"] == 256 and c["lr"] == 0.003][0],
                 "strict": next((c for c in ladder if c["val"] >= val - 1e-9), None),
                 "margin": next((c for c in ladder if c["val"] >= val - 0.01 - 1e-9), None)}
        for k, c in picks.items():
            if c is None:
                continue
            p = lambda n, c=c: n["method"] != meth and n.get("kind") == c["kind"] and n["width"] == c["width"] and n["lr"] == c["lr"]
            ratios = [ns(s, lambda n: n["method"] == meth) / ns(s, p) for s in range(3)]
            o["rows"][k] = dict(c, time_ratio=float(np.mean(ratios)), lo=min(ratios), hi=max(ratios),
                                r=sops / c["M"], d=analog / c["M"])
        out[name] = o
    out["configs"] = conf
    S[lib] = out
json.dump(S, open(os.path.join(HERE, "res_row_summary.json"), "w"), indent=1)
for lib in S:
    print(lib)
    for c in sorted(S[lib]["configs"], key=lambda c: c["M"]):
        print("  conv", c)
    for k in ("learned", "fixed"):
        o = S[lib][k]
        print(" ", k, o["val"], o["acc"], o["sops"], o["analog"])
        for kk, v in o["rows"].items():
            print("    ", kk, v)
