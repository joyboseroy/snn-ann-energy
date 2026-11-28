"""Synaptic operations of the spiking text networks, counted again after rounding weights to 8 bits.

Same counting rule and the same test chunks as lang.py, so only the rounding differs.

Usage: python recount_text.py --data input.txt --out res_recount_text.json
"""
import argparse, json
import torch
import lang
from quant8 import quantise_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _, _, te, vocab = lang.load(a.data)
    res = []
    for seed in (0, 1):
        saved = {r["model"]: r for r in json.load(open(f"res_lang_{seed}.json"))["runs"]}
        saved.update({r["model"]: r for r in json.load(open(f"res_stf_{seed}.json"))["runs"]})
        for name in ("slstm", "rsnn", "stf1", "stf2", "stf4"):
            model, seq = lang.make(name, vocab)[:2]
            model.load_state_dict(torch.load(f"{name}_seed{seed}.pt", weights_only=True))
            counts = []
            for rounded in (False, True):
                if rounded:
                    quantise_weights(model)
                _, rec = lang.evaluate(model, te, seq, limit=60, count=True)
                counts.append(((rec["sops"] + rec["attn_sops"]) / rec["tokens"], rec["updates"] / rec["tokens"]))
            want = saved[name]["sops"] + saved[name]["attn_sops"]
            assert abs(counts[0][0] - want) / want < 1e-4, (seed, name, counts[0][0], want)
            res.append({"seed": seed, "model": name, "work": counts[0][0], "work8": counts[1][0],
                        "updates": counts[0][1], "updates8": counts[1][1]})
            print(res[-1], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
